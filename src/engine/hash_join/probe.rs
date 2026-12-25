//! Vectorized hash-join probe engine, `PipelineGraph` build/probe/right-emit integration,
//! residual predicate evaluation, and output batch materialization.

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::any::Any;
use core::sync::atomic::{AtomicUsize, Ordering};

use crate::host::{CancelToken, Executor, SyncLock};
use crate::ir::{JoinKind, JoinSpec};
use crate::model::columnar::hash::hash_numeric_i64;
use crate::model::columnar::{
    BATCH_SIZE, BudgetAccount, ColumnData, ColumnVector, DynamicFilter, DynamicFilterSlot,
    LogicalType, OwnedBatch, SelectivityGate, ValidityBitmap, VectorBatch,
};

use super::super::EngineError;
use super::super::budget::{DEFAULT_SPILL_FLOOR_BYTES, MemoryReservation};
use super::super::eval_ops::{extract_col_bool, hash_batch_key_cols};
use super::super::filter::eval_expr;
use super::super::pipeline::{
    BatchSink, OpStatus, PipelineSink, PushOperator, SinkContext, StageArtifact, WorkerSink,
};
use super::super::row_store::{RowBlockStore, RowId, RowLayout};
use super::super::sort::{
    append_indexed_col_rows, col_row_is_null, flush_col_arena, push_default_slot,
};
use super::super::source::MorselSource;
use super::super::unwrap_dict_type;
use super::table::{
    JoinHashTable, JoinTableKind, PerfectLayout, PrimaryIndex, UnchainedPayload, bloom_tag,
};

/// Shared immutable build-side artifact published into [`super::super::ArtifactStore`] by
/// [`HashJoinBuildSink`] and consumed lock-free by parallel [`HashJoinProbeOp`]s and
/// [`HashJoinRightEmitSource`].
pub struct JoinBuildArtifact {
    pub(crate) store: RowBlockStore,
    pub(crate) table: JoinHashTable,
    pub(crate) spec: JoinSpec,
    pub(crate) build_schema: Vec<LogicalType>,
    pub(crate) dynamic_filter: Option<Arc<DynamicFilter>>,
    pub(crate) left_delim: Option<SyncLock<Option<LeftDelimDedup>>>,
    pub(crate) _pinned_res: MemoryReservation,
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<JoinBuildArtifact>();
};

impl JoinBuildArtifact {
    /// Returns the number of rows stored on the build side.
    #[inline]
    #[must_use]
    pub fn build_rows(&self) -> usize {
        self.store.len()
    }

    /// Returns which hash table strategy (`PerfectArray` or `Unchained`) was selected.
    #[inline]
    #[must_use]
    pub const fn table_kind(&self) -> JoinTableKind {
        self.table.kind()
    }

    /// Returns the 4-tier [`DynamicFilter`] built from this build side, if enabled.
    #[inline]
    #[must_use]
    pub fn dynamic_filter(&self) -> Option<&Arc<DynamicFilter>> {
        self.dynamic_filter.as_ref()
    }

    /// Returns the build side's logical schema.
    #[inline]
    #[must_use]
    pub fn build_schema(&self) -> &[LogicalType] {
        &self.build_schema
    }

    /// Returns the [`JoinSpec`] used to build this artifact.
    #[inline]
    #[must_use]
    pub const fn spec(&self) -> &JoinSpec {
        &self.spec
    }

    /// Builds a [`JoinBuildArtifact`] directly from in-memory right-side batches.
    pub fn build_from_batches(
        build_batches: &[VectorBatch<'_>],
        build_schema: &[LogicalType],
        spec: &JoinSpec,
        seed: u64,
        budget: &super::super::BudgetPool,
        exec: Option<&dyn Executor>,
    ) -> Result<Self, EngineError> {
        let flat_schema: Vec<LogicalType> = build_schema.iter().map(unwrap_dict_type).collect();
        let mut res = budget.register_pinned_reservation();
        let refs: Vec<&VectorBatch<'_>> = build_batches.iter().collect();
        let store = RowBlockStore::from_batches_parallel(
            RowLayout::new(&flat_schema),
            &refs,
            exec,
            None,
            |bytes| res.set_usage(bytes),
        )?;
        let allow_df = matches!(
            spec.kind,
            JoinKind::Inner | JoinKind::Right | JoinKind::Semi
        ) && !spec.key_null_eq(0);
        let (table, df_opt) = JoinHashTable::build(
            &store,
            spec,
            seed,
            allow_df && spec.dynamic_filter.enabled,
            exec,
        )?;
        res.set_usage(
            store
                .estimated_bytes()
                .saturating_add(table.index_memory_bytes()),
        )?;
        Ok(Self {
            store,
            table,
            spec: spec.clone(),
            build_schema: flat_schema,
            dynamic_filter: df_opt.map(Arc::new),
            left_delim: (spec.kind == JoinKind::LeftDelim).then(|| SyncLock::new(None)),
            _pinned_res: res,
        })
    }
}

/// Probe-side deduplication state (`htProj` on left side) for [`JoinKind::LeftDelim`].
pub(crate) struct LeftDelimDedup {
    store: RowBlockStore,
    buckets: Vec<u32>,
    mask: usize,
    seed: u64,
}

impl LeftDelimDedup {
    pub(crate) fn new(left_schema: &[LogicalType], seed: u64) -> Self {
        Self {
            store: RowBlockStore::new(RowLayout::new(left_schema)),
            buckets: vec![u32::MAX; 64],
            mask: 63,
            seed,
        }
    }

    pub(crate) fn insert_if_new(
        &mut self,
        batch: &VectorBatch<'_>,
        phys: usize,
        left_keys: &[usize],
        null_eq: &[bool],
    ) -> Result<bool, EngineError> {
        if self.store.len() * 2 >= self.buckets.len() {
            let new_cap = (self.buckets.len() * 2).max(64);
            let new_mask = new_cap - 1;
            let mut next = vec![u32::MAX; new_cap];
            for r in 0..self.store.len() {
                let rid = RowId(r as u32);
                let mut slot =
                    (self.store.hash_row_cols(rid, left_keys, self.seed) as usize) & new_mask;
                while next[slot] != u32::MAX {
                    slot = (slot + 1) & new_mask;
                }
                next[slot] = rid.0;
            }
            self.buckets = next;
            self.mask = new_mask;
        }
        let mut slot =
            (hash_batch_key_cols(batch, phys, left_keys, self.seed) as usize) & self.mask;
        while self.buckets[slot] != u32::MAX {
            if self.store.eq_row_vs_batch_mapped(
                RowId(self.buckets[slot]),
                batch,
                phys,
                left_keys,
                left_keys,
                null_eq,
                true,
            ) {
                return Ok(false);
            }
            slot = (slot + 1) & self.mask;
        }
        self.buckets[slot] = self.store.append_row(batch, phys)?.0;
        Ok(true)
    }
}

/// Gathers non-empty `rows` (`<= BATCH_SIZE`) from `batch` into a dense [`OwnedBatch`].
#[inline]
pub(crate) fn gather_to_owned_batch(batch: &VectorBatch<'_>, rows: &[u32]) -> OwnedBatch {
    gather_to_owned_batch_ex(batch, rows, false)
}

#[inline]
fn gather_to_owned_batch_ex(
    batch: &VectorBatch<'_>,
    rows: &[u32],
    is_identity: bool,
) -> OwnedBatch {
    let n = rows.len();
    assert!(n > 0 && n <= BATCH_SIZE);
    let mut columns = Vec::with_capacity(batch.columns.len());
    for col in &batch.columns {
        if is_identity && col.is_fast_all_valid() && col.absent().is_none() {
            macro_rules! copy_flat {
                ($($var:ident),+) => {
                    match &col.data {
                        $(ColumnData::$var(s) => {
                            let mut v = Vec::with_capacity(n);
                            v.extend_from_slice(&s[..n]);
                            columns.push(ColumnVector::new(col.logical_type.clone(), ColumnData::$var(v)));
                            continue;
                        })+
                        _ => {}
                    }
                };
            }
            copy_flat!(FlatI64, FlatF64, FlatI32, FlatU64, FlatI128, FlatBool);
        }
        let mut dst = ColumnVector::new_empty(col.logical_type.clone(), n);
        let (mut bm, mut ab, mut arena) = (None, None, Vec::new());
        let _ = append_indexed_col_rows(col, rows, 0, &mut dst.data, &mut bm, &mut ab, &mut arena);
        let _ = flush_col_arena(&mut dst.data, &mut arena, None);
        dst.set_validity_and_absent(bm, ab);
        columns.push(dst);
    }
    VectorBatch {
        columns,
        sel: None,
        raw_len: n,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    }
}

/// Builds a 3VL nullable `Bool` column from `marks` (`Some(true)`, `Some(false)`, `None`).
pub(crate) fn build_mark_column(marks: &[Option<bool>]) -> ColumnVector<'static> {
    let n = marks.len();
    let mut vals = Vec::with_capacity(n);
    let mut bm = ValidityBitmap::all_valid(n);
    let mut any_null = false;
    for (i, &m) in marks.iter().enumerate() {
        match m {
            Some(true) => vals.push(1),
            Some(false) => vals.push(0),
            None => {
                vals.push(0);
                bm.set_null(i);
                any_null = true;
            }
        }
    }
    ColumnVector::with_validity(
        LogicalType::Bool,
        ColumnData::FlatBool(vals),
        any_null.then_some(bm),
    )
}

/// Appends all-NULL columns matching `schema` onto `batch`.
pub(crate) fn append_null_cols(batch: &mut OwnedBatch, schema: &[LogicalType]) {
    let n = batch.len();
    for ty in schema {
        let mut nc = ColumnVector::new_empty(unwrap_dict_type(ty), n);
        for _ in 0..n {
            push_default_slot(&mut nc.data);
        }
        nc.set_arrow_validity(Some(ValidityBitmap::all_null(n)));
        batch.columns.push(nc);
    }
}

/// Materializes a `(left_batch[left_rows], right_store[right_rows])` chunk.
pub(crate) fn materialize_join_chunk(
    left_batch: &VectorBatch<'_>,
    left_rows: &[u32],
    right_store: &RowBlockStore,
    right_rows: &[Option<RowId>],
    batch_seq: u64,
    budget: Option<&Arc<dyn BudgetAccount>>,
) -> Result<OwnedBatch, EngineError> {
    materialize_join_chunk_opt(
        left_batch,
        left_rows,
        false,
        right_store,
        right_rows,
        batch_seq,
        budget,
    )
}

#[inline]
fn materialize_join_chunk_opt(
    left_batch: &VectorBatch<'_>,
    left_rows: &[u32],
    left_identity: bool,
    right_store: &RowBlockStore,
    right_rows: &[Option<RowId>],
    batch_seq: u64,
    budget: Option<&Arc<dyn BudgetAccount>>,
) -> Result<OwnedBatch, EngineError> {
    let mut left_part = gather_to_owned_batch_ex(left_batch, left_rows, left_identity);
    let right_part = right_store.gather_optional_to_batch(right_rows, batch_seq, budget)?;
    left_part.columns.extend(right_part.columns);
    left_part.raw_len = left_rows.len();
    left_part.sel = None;
    left_part.batch_seq = batch_seq;
    Ok(left_part)
}

#[inline]
fn materialize_join_chunk_non_null(
    left_batch: &VectorBatch<'_>,
    left_rows: &[u32],
    left_identity: bool,
    right_store: &RowBlockStore,
    right_rows: &[RowId],
    batch_seq: u64,
    budget: Option<&Arc<dyn BudgetAccount>>,
) -> Result<OwnedBatch, EngineError> {
    let mut left_part = gather_to_owned_batch_ex(left_batch, left_rows, left_identity);
    let right_part = right_store.gather_to_batch(right_rows, batch_seq, budget)?;
    left_part.columns.extend(right_part.columns);
    left_part.raw_len = left_rows.len();
    left_part.sel = None;
    left_part.batch_seq = batch_seq;
    Ok(left_part)
}

/// Reusable worker-local scratch buffers for [`HashJoinProbeOp`].
#[derive(Default)]
pub(crate) struct ProbeScratch {
    amq_sel: Vec<u32>,
    out_l: Vec<u32>,
    out_r: Vec<RowId>,
    out_r_opt: Vec<Option<RowId>>,
}

/// Hoisted batch-level probe fast path for single-key all-valid `FlatI64`/`FlatI32` probe keys
/// without `residual_expr` or `LeftDelim`.
#[allow(clippy::too_many_arguments)]
fn probe_batch_i64_fast<T: Copy>(
    artifact: &JoinBuildArtifact,
    probe_batch: &VectorBatch<'_>,
    keys: &[T],
    active_rows: Option<&[u32]>,
    active_len: usize,
    seq_counter: &mut u64,
    budget: Option<&Arc<dyn BudgetAccount>>,
    scratch: &mut ProbeScratch,
    out_batches: &mut VecDeque<OwnedBatch>,
    to_i64: impl Fn(T) -> i64 + Copy,
) -> Result<bool, EngineError> {
    let (spec, store, table) = (&artifact.spec, &artifact.store, &artifact.table);
    let kind = spec.kind;
    let mark_build = matches!(kind, JoinKind::Right | JoinKind::Full);
    let preserve_left = matches!(kind, JoinKind::Left | JoinKind::Full);

    scratch.out_l.clear();
    scratch.out_r.clear();
    scratch.out_r_opt.clear();

    macro_rules! flush_non_null {
        ($ident:expr) => {
            if !scratch.out_l.is_empty() {
                if scratch.out_l.len() <= BATCH_SIZE {
                    let b = materialize_join_chunk_non_null(
                        probe_batch,
                        &scratch.out_l,
                        $ident,
                        store,
                        &scratch.out_r,
                        *seq_counter,
                        budget,
                    )?;
                    *seq_counter += 1;
                    out_batches.push_back(b);
                } else {
                    for (lc, rc) in scratch
                        .out_l
                        .chunks(BATCH_SIZE)
                        .zip(scratch.out_r.chunks(BATCH_SIZE))
                    {
                        let b = materialize_join_chunk_non_null(
                            probe_batch,
                            lc,
                            false,
                            store,
                            rc,
                            *seq_counter,
                            budget,
                        )?;
                        *seq_counter += 1;
                        out_batches.push_back(b);
                    }
                }
                scratch.out_l.clear();
                scratch.out_r.clear();
            }
        };
    }
    macro_rules! flush_left_only {
        () => {
            if !scratch.out_l.is_empty() {
                if scratch.out_l.len() <= BATCH_SIZE {
                    let ident = active_rows.is_none() && scratch.out_l.len() == probe_batch.raw_len;
                    let mut b = gather_to_owned_batch_ex(probe_batch, &scratch.out_l, ident);
                    b.batch_seq = *seq_counter;
                    *seq_counter += 1;
                    out_batches.push_back(b);
                } else {
                    for chunk in scratch.out_l.chunks(BATCH_SIZE) {
                        let mut b = gather_to_owned_batch_ex(probe_batch, chunk, false);
                        b.batch_seq = *seq_counter;
                        *seq_counter += 1;
                        out_batches.push_back(b);
                    }
                }
                scratch.out_l.clear();
            }
        };
    }
    macro_rules! flush_opt {
        ($ident:expr) => {
            if !scratch.out_l.is_empty() {
                let b = materialize_join_chunk_opt(
                    probe_batch,
                    &scratch.out_l,
                    $ident,
                    store,
                    &scratch.out_r_opt,
                    *seq_counter,
                    budget,
                )?;
                *seq_counter += 1;
                out_batches.push_back(b);
                scratch.out_l.clear();
                scratch.out_r_opt.clear();
            }
        };
    }

    macro_rules! for_active {
        ($phys:ident, $pk:ident => $body:block) => {
            match active_rows {
                None => {
                    for ($phys, &raw_k) in keys[..active_len].iter().enumerate() {
                        let $pk = to_i64(raw_k);
                        $body
                    }
                }
                Some(sel) => {
                    for &r_u32 in sel {
                        let $phys = r_u32 as usize;
                        let $pk = to_i64(keys[$phys]);
                        $body
                    }
                }
            }
        };
    }

    match &table.primary {
        PrimaryIndex::Perfect(perf) => {
            let (min_u, range_len) = (perf.min_key as u64, perf.range_len as u64);
            match kind {
                JoinKind::Semi | JoinKind::Anti => {
                    let want = kind == JoinKind::Semi;
                    macro_rules! scan_sa {
                        ($check:expr) => {
                            for_active!(r, k => {
                                if ($check)(k) == want {
                                    scratch.out_l.push(r as u32);
                                }
                            });
                        };
                    }
                    match &perf.layout {
                        PerfectLayout::DenseFull { .. } => {
                            scan_sa!(|k: i64| (k as u64).wrapping_sub(min_u) < range_len);
                        }
                        PerfectLayout::UniqueSparse { present, .. } => {
                            scan_sa!(|k: i64| {
                                let off = (k as u64).wrapping_sub(min_u);
                                off < range_len
                                    && (present[(off as usize) >> 6] & (1u64 << (off & 63))) != 0
                            });
                        }
                        PerfectLayout::Multi { offsets, .. } => {
                            scan_sa!(|k: i64| {
                                let off = (k as u64).wrapping_sub(min_u);
                                off < range_len && offsets[off as usize] < offsets[off as usize + 1]
                            });
                        }
                    }
                    flush_left_only!();
                }
                JoinKind::Inner | JoinKind::Right => match &perf.layout {
                    PerfectLayout::DenseFull { row_ids } => {
                        for_active!(r, k => {
                            let off = (k as u64).wrapping_sub(min_u);
                            if off < range_len {
                                let rid = row_ids[off as usize];
                                if mark_build {
                                    table.mark_matched(rid);
                                }
                                scratch.out_l.push(r as u32);
                                scratch.out_r.push(rid);
                            }
                        });
                        let ident =
                            active_rows.is_none() && scratch.out_l.len() == probe_batch.raw_len;
                        flush_non_null!(ident);
                    }
                    PerfectLayout::UniqueSparse { present, row_ids } => {
                        for_active!(r, k => {
                            let off = (k as u64).wrapping_sub(min_u);
                            if off < range_len {
                                let idx = off as usize;
                                if (present[idx >> 6] & (1u64 << (idx & 63))) != 0 {
                                    let rid = row_ids[idx];
                                    if mark_build {
                                        table.mark_matched(rid);
                                    }
                                    scratch.out_l.push(r as u32);
                                    scratch.out_r.push(rid);
                                }
                            }
                        });
                        let ident =
                            active_rows.is_none() && scratch.out_l.len() == probe_batch.raw_len;
                        flush_non_null!(ident);
                    }
                    PerfectLayout::Multi { offsets, row_ids } => {
                        for_active!(r, k => {
                            let off = (k as u64).wrapping_sub(min_u);
                            if off < range_len {
                                let idx = off as usize;
                                for &rid in
                                    &row_ids[offsets[idx] as usize..offsets[idx + 1] as usize]
                                {
                                    if mark_build {
                                        table.mark_matched(rid);
                                    }
                                    scratch.out_l.push(r as u32);
                                    scratch.out_r.push(rid);
                                    if scratch.out_l.len() >= BATCH_SIZE {
                                        flush_non_null!(false);
                                    }
                                }
                            }
                        });
                        flush_non_null!(false);
                    }
                },
                JoinKind::Left | JoinKind::Full => {
                    let mut all_1to1 = active_rows.is_none();
                    for i in 0..active_len {
                        let phys = active_rows.map_or(i, |s| s[i] as usize);
                        let rids = perf.probe_i64(to_i64(keys[phys]));
                        if rids.is_empty() {
                            scratch.out_l.push(phys as u32);
                            scratch.out_r_opt.push(None);
                            if scratch.out_l.len() >= BATCH_SIZE {
                                flush_opt!(false);
                                all_1to1 = false;
                            }
                        } else {
                            all_1to1 &= rids.len() == 1;
                            for &rid in rids {
                                if mark_build {
                                    table.mark_matched(rid);
                                }
                                scratch.out_l.push(phys as u32);
                                scratch.out_r_opt.push(Some(rid));
                                if scratch.out_l.len() >= BATCH_SIZE {
                                    let ident = all_1to1
                                        && i + 1 == active_len
                                        && scratch.out_l.len() == probe_batch.raw_len;
                                    flush_opt!(ident);
                                    all_1to1 = false;
                                }
                            }
                        }
                    }
                    flush_opt!(all_1to1 && scratch.out_l.len() == probe_batch.raw_len);
                }
                _ => return Ok(false),
            }
            Ok(true)
        }
        PrimaryIndex::Unchained(ut) => {
            let UnchainedPayload::InlineI64(pairs) = &ut.payload else {
                return Ok(false);
            };
            let seed = table.seed;
            let shift = ut.slot_shift;
            let dir = ut.dir.as_slice();
            let pairs = pairs.as_slice();

            if matches!(kind, JoinKind::Inner | JoinKind::Right | JoinKind::Semi) {
                const CHUNK: usize = 64;
                let mut cand_row = [0u32; CHUNK + 1];
                let mut cand_key = [0i64; CHUNK + 1];
                let mut cand_slot = [0usize; CHUNK + 1];
                let mut cand_entry = [0u64; CHUNK + 1];

                let mut pos = 0usize;
                while pos < active_len {
                    let clen = (active_len - pos).min(CHUNK);
                    let mut n_cand = 0usize;
                    match active_rows {
                        None => {
                            for (off, &raw_k) in keys[pos..pos + clen].iter().enumerate() {
                                let pk = to_i64(raw_k);
                                let h = hash_numeric_i64(pk, seed);
                                let slot = (h >> shift) as usize;
                                let entry = dir[slot + 1];
                                let tag = u64::from(bloom_tag(h));
                                cand_row[n_cand] = (pos + off) as u32;
                                cand_key[n_cand] = pk;
                                cand_slot[n_cand] = slot;
                                cand_entry[n_cand] = entry;
                                n_cand += usize::from((!entry & tag) == 0);
                            }
                        }
                        Some(sel) => {
                            for &r_u32 in &sel[pos..pos + clen] {
                                let pk = to_i64(keys[r_u32 as usize]);
                                let h = hash_numeric_i64(pk, seed);
                                let slot = (h >> shift) as usize;
                                let entry = dir[slot + 1];
                                let tag = u64::from(bloom_tag(h));
                                cand_row[n_cand] = r_u32;
                                cand_key[n_cand] = pk;
                                cand_slot[n_cand] = slot;
                                cand_entry[n_cand] = entry;
                                n_cand += usize::from((!entry & tag) == 0);
                            }
                        }
                    }

                    if kind == JoinKind::Semi {
                        for c in 0..n_cand {
                            let pk = cand_key[c];
                            let s = (dir[cand_slot[c]] >> 16) as usize;
                            let e = (cand_entry[c] >> 16) as usize;
                            if pairs[s..e].iter().any(|&(k, _)| k == pk) {
                                scratch.out_l.push(cand_row[c]);
                            }
                        }
                    } else {
                        for c in 0..n_cand {
                            let pk = cand_key[c];
                            let s = (dir[cand_slot[c]] >> 16) as usize;
                            let e = (cand_entry[c] >> 16) as usize;
                            let prow = cand_row[c];
                            for &(k, rid) in &pairs[s..e] {
                                if k == pk {
                                    if mark_build {
                                        table.mark_matched(rid);
                                    }
                                    scratch.out_l.push(prow);
                                    scratch.out_r.push(rid);
                                    if scratch.out_l.len() >= BATCH_SIZE {
                                        flush_non_null!(false);
                                    }
                                }
                            }
                        }
                    }
                    pos += clen;
                }
                if kind == JoinKind::Semi {
                    flush_left_only!();
                } else {
                    flush_non_null!(false);
                }
                return Ok(true);
            }

            if kind == JoinKind::Anti {
                for i in 0..active_len {
                    let phys = active_rows.map_or(i, |s| s[i] as usize);
                    let pk = to_i64(keys[phys]);
                    let h = hash_numeric_i64(pk, seed);
                    let slot = (h >> shift) as usize;
                    let entry = dir[slot + 1];
                    let hit = (!entry & u64::from(bloom_tag(h))) == 0 && {
                        let s = (dir[slot] >> 16) as usize;
                        let e = (entry >> 16) as usize;
                        pairs[s..e].iter().any(|&(k, _)| k == pk)
                    };
                    if !hit {
                        scratch.out_l.push(phys as u32);
                    }
                }
                flush_left_only!();
                return Ok(true);
            }

            if preserve_left {
                let mut all_1to1 = active_rows.is_none();
                for i in 0..active_len {
                    let phys = active_rows.map_or(i, |s| s[i] as usize);
                    let pk = to_i64(keys[phys]);
                    let h = hash_numeric_i64(pk, seed);
                    let slot = (h >> shift) as usize;
                    let entry = dir[slot + 1];
                    let mut matched = 0usize;
                    if (!entry & u64::from(bloom_tag(h))) == 0 {
                        let s = (dir[slot] >> 16) as usize;
                        let e = (entry >> 16) as usize;
                        for &(k, rid) in &pairs[s..e] {
                            if k == pk {
                                matched += 1;
                                if matched > 1 {
                                    all_1to1 = false;
                                }
                                if mark_build {
                                    table.mark_matched(rid);
                                }
                                scratch.out_l.push(phys as u32);
                                scratch.out_r_opt.push(Some(rid));
                                if scratch.out_l.len() >= BATCH_SIZE {
                                    let ident = all_1to1
                                        && i + 1 == active_len
                                        && scratch.out_l.len() == probe_batch.raw_len;
                                    flush_opt!(ident);
                                    all_1to1 = false;
                                }
                            }
                        }
                    }
                    if matched == 0 {
                        scratch.out_l.push(phys as u32);
                        scratch.out_r_opt.push(None);
                        if scratch.out_l.len() >= BATCH_SIZE {
                            let ident = all_1to1
                                && i + 1 == active_len
                                && scratch.out_l.len() == probe_batch.raw_len;
                            flush_opt!(ident);
                            all_1to1 = false;
                        }
                    }
                }
                let ident = all_1to1 && scratch.out_l.len() == probe_batch.raw_len;
                flush_opt!(ident);
                return Ok(true);
            }
            Ok(false)
        }
    }
}

/// Evaluates `residual_expr` on combined `[left_cols..., right_cols...]`, returning 3VL results.
pub(crate) fn eval_residual_3vl(
    combined: &OwnedBatch,
    spec: &JoinSpec,
) -> Result<Vec<Option<bool>>, EngineError> {
    let Some(expr) = &spec.residual_expr else {
        return Ok(vec![Some(true); combined.len()]);
    };
    let res_col = eval_expr(combined, expr, spec.dialect)?;
    Ok((0..combined.len())
        .map(|i| {
            (!col_row_is_null(&res_col, i)).then(|| extract_col_bool(&res_col, i).unwrap_or(false))
        })
        .collect())
}

/// Filters `cand_rids` in place using `spec.residual_expr`, returning `true` if any discarded
/// candidate evaluated to `NULL` (3VL unknown).
pub(crate) fn filter_residual_candidates(
    probe_batch: &VectorBatch<'_>,
    phys: usize,
    store: &RowBlockStore,
    cand_rids: &mut Vec<RowId>,
    spec: &JoinSpec,
    budget: Option<&Arc<dyn BudgetAccount>>,
) -> Result<bool, EngineError> {
    if spec.residual_expr.is_none() || cand_rids.is_empty() {
        return Ok(false);
    }
    let mut saw_null = false;
    let mut kept = Vec::with_capacity(cand_rids.len());
    let mut l_rows = Vec::with_capacity(cand_rids.len().min(BATCH_SIZE));
    let mut r_rows = Vec::with_capacity(cand_rids.len().min(BATCH_SIZE));
    for chunk in cand_rids.chunks(BATCH_SIZE) {
        l_rows.clear();
        l_rows.resize(chunk.len(), phys as u32);
        r_rows.clear();
        r_rows.extend(chunk.iter().copied().map(Some));
        let comb = materialize_join_chunk(probe_batch, &l_rows, store, &r_rows, 0, budget)?;
        for (idx, flag) in eval_residual_3vl(&comb, spec)?.into_iter().enumerate() {
            match flag {
                Some(true) => kept.push(chunk[idx]),
                None => saw_null = true,
                Some(false) => {}
            }
        }
    }
    *cand_rids = kept;
    Ok(saw_null)
}

#[allow(clippy::too_many_arguments)]
fn probe_batch_with_residual(
    artifact: &JoinBuildArtifact,
    probe_batch: &VectorBatch<'_>,
    active_rows: Option<&[u32]>,
    active_len: usize,
    seq_counter: &mut u64,
    budget: Option<&Arc<dyn BudgetAccount>>,
    out_batches: &mut VecDeque<OwnedBatch>,
) -> Result<(), EngineError> {
    let (spec, store, table) = (&artifact.spec, &artifact.store, &artifact.table);
    let kind = spec.kind;
    let preserve_left = matches!(kind, JoinKind::Left | JoinKind::Full | JoinKind::Single);
    let mark_build = matches!(kind, JoinKind::Right | JoinKind::Full);
    let emit_pairs = !matches!(kind, JoinKind::Semi | JoinKind::Anti | JoinKind::Mark);

    let mut row_matched = vec![false; active_len];
    let mut row_res_null = if kind == JoinKind::Mark {
        vec![false; active_len]
    } else {
        Vec::new()
    };
    let mut row_single_cnt = if kind == JoinKind::Single {
        vec![0u8; active_len]
    } else {
        Vec::new()
    };

    let mut cand_rids: Vec<RowId> = Vec::with_capacity(8);
    let mut pair_idx: Vec<usize> = Vec::with_capacity(BATCH_SIZE);
    let mut pair_l: Vec<u32> = Vec::with_capacity(BATCH_SIZE);
    let mut pair_r: Vec<Option<RowId>> = Vec::with_capacity(BATCH_SIZE);

    macro_rules! eval_pair_chunk {
        () => {
            if !pair_l.is_empty() {
                let mut comb = materialize_join_chunk(
                    probe_batch,
                    &pair_l,
                    store,
                    &pair_r,
                    *seq_counter,
                    budget,
                )?;
                let flags = eval_residual_3vl(&comb, spec)?;
                let mut keep_sel = if emit_pairs {
                    Vec::with_capacity(flags.len())
                } else {
                    Vec::new()
                };
                for (ci, flag) in flags.into_iter().enumerate() {
                    let ai = pair_idx[ci];
                    match flag {
                        Some(true) => {
                            if kind == JoinKind::Single {
                                let next_c = row_single_cnt[ai].saturating_add(1);
                                if next_c > 1 {
                                    return Err(EngineError::CardinalityViolation(
                                        "single join matched more than one build row",
                                    ));
                                }
                                row_single_cnt[ai] = next_c;
                            }
                            row_matched[ai] = true;
                            if mark_build && let Some(rid) = pair_r[ci] {
                                table.mark_matched(rid);
                            }
                            if emit_pairs {
                                keep_sel.push(ci as u32);
                            }
                        }
                        None => {
                            if kind == JoinKind::Mark {
                                row_res_null[ai] = true;
                            }
                        }
                        Some(false) => {}
                    }
                }
                if emit_pairs && !keep_sel.is_empty() {
                    if keep_sel.len() < comb.len() {
                        comb.sel = Some(keep_sel);
                        comb.compact();
                    }
                    comb.batch_seq = *seq_counter;
                    *seq_counter += 1;
                    out_batches.push_back(comb);
                }
                pair_idx.clear();
                pair_l.clear();
                pair_r.clear();
            }
        };
    }

    for i in 0..active_len {
        let phys = active_rows.map_or(i, |s| s[i] as usize);
        table.probe_row_matches(store, probe_batch, phys, spec, &mut cand_rids);
        for &rid in &cand_rids {
            pair_idx.push(i);
            pair_l.push(phys as u32);
            pair_r.push(Some(rid));
            if pair_l.len() >= BATCH_SIZE {
                eval_pair_chunk!();
            }
        }
    }
    eval_pair_chunk!();

    match kind {
        JoinKind::Semi | JoinKind::Anti => {
            let mut kept = Vec::with_capacity(active_len);
            for (i, &matched) in row_matched.iter().enumerate() {
                if (kind == JoinKind::Semi) == matched {
                    kept.push(active_rows.map_or(i as u32, |s| s[i]));
                }
            }
            for chunk in kept.chunks(BATCH_SIZE) {
                let mut b = gather_to_owned_batch(probe_batch, chunk);
                b.batch_seq = *seq_counter;
                *seq_counter += 1;
                out_batches.push_back(b);
            }
        }
        JoinKind::Mark => {
            let mut left_idx = Vec::with_capacity(active_len);
            let mut marks = Vec::with_capacity(active_len);
            for i in 0..active_len {
                let phys = active_rows.map_or(i, |s| s[i] as usize);
                left_idx.push(phys as u32);
                let m = if row_matched[i] {
                    Some(true)
                } else if row_res_null[i]
                    || table.probe_mark_has_null_match(store, probe_batch, phys, spec, budget)?
                {
                    None
                } else {
                    Some(false)
                };
                marks.push(m);
            }
            for (idx_chunk, m_chunk) in left_idx.chunks(BATCH_SIZE).zip(marks.chunks(BATCH_SIZE)) {
                let mut out = gather_to_owned_batch(probe_batch, idx_chunk);
                out.columns.push(build_mark_column(m_chunk));
                out.batch_seq = *seq_counter;
                *seq_counter += 1;
                out_batches.push_back(out);
            }
        }
        _ if preserve_left => {
            let mut unm = Vec::new();
            for (i, &matched) in row_matched.iter().enumerate() {
                if !matched {
                    unm.push(active_rows.map_or(i as u32, |s| s[i]));
                }
            }
            for chunk in unm.chunks(BATCH_SIZE) {
                let mut b = gather_to_owned_batch(probe_batch, chunk);
                append_null_cols(&mut b, &artifact.build_schema);
                b.batch_seq = *seq_counter;
                *seq_counter += 1;
                out_batches.push_back(b);
            }
        }
        _ => {}
    }
    Ok(())
}

/// Probes `probe_batch` against `artifact`, pushing resulting [`OwnedBatch`] chunks (`<= BATCH_SIZE`)
/// into `out_batches`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn probe_batch_into_chunks(
    artifact: &JoinBuildArtifact,
    probe_batch: &VectorBatch<'_>,
    df_gate: &mut SelectivityGate,
    seq_counter: &mut u64,
    budget: Option<&Arc<dyn BudgetAccount>>,
    out_batches: &mut VecDeque<OwnedBatch>,
) -> Result<(), EngineError> {
    let mut scratch = ProbeScratch::default();
    probe_batch_into_chunks_with_scratch(
        artifact,
        probe_batch,
        df_gate,
        seq_counter,
        budget,
        &mut scratch,
        out_batches,
    )
}

#[allow(clippy::too_many_arguments)]
fn probe_batch_into_chunks_with_scratch(
    artifact: &JoinBuildArtifact,
    probe_batch: &VectorBatch<'_>,
    df_gate: &mut SelectivityGate,
    seq_counter: &mut u64,
    budget: Option<&Arc<dyn BudgetAccount>>,
    scratch: &mut ProbeScratch,
    out_batches: &mut VecDeque<OwnedBatch>,
) -> Result<(), EngineError> {
    let n = probe_batch.len();
    if n == 0 {
        return Ok(());
    }
    let (spec, store, table) = (&artifact.spec, &artifact.store, &artifact.table);
    let (kind, sel) = (spec.kind, probe_batch.sel.as_deref());

    // Semi-join fast path: exact Tier 0/1 DynamicFilter skips probe HT completely when types match.
    if kind == JoinKind::Semi
        && spec.residual_expr.is_none()
        && spec.left_keys.len() == 1
        && !spec.key_null_eq(0)
        && let Some(df) = &artifact.dynamic_filter
        && df.is_exact()
    {
        let probe_ty = unwrap_dict_type(&probe_batch.columns[spec.left_keys[0]].logical_type);
        let build_ty = &artifact.build_schema[spec.right_keys[0]];
        if df.is_exact_for_types(&probe_ty, build_ty) {
            df.eval_column(
                &probe_batch.columns[spec.left_keys[0]],
                sel,
                probe_batch.raw_len,
                &mut scratch.out_l,
                None,
            );
            for chunk in scratch.out_l.chunks(BATCH_SIZE) {
                let mut b = gather_to_owned_batch(probe_batch, chunk);
                b.batch_seq = *seq_counter;
                *seq_counter += 1;
                out_batches.push_back(b);
            }
            return Ok(());
        }
    }

    let use_amq = matches!(kind, JoinKind::Inner | JoinKind::Semi)
        && !spec.key_null_eq(0)
        && artifact
            .dynamic_filter
            .as_ref()
            .is_some_and(|df| df.is_always_false() || df_gate.is_active());
    if use_amq && let Some(df) = &artifact.dynamic_filter {
        df.eval_column(
            &probe_batch.columns[spec.left_keys[0]],
            sel,
            probe_batch.raw_len,
            &mut scratch.amq_sel,
            Some(df_gate),
        );
        if scratch.amq_sel.is_empty() {
            return Ok(());
        }
    }
    let amq_sel_taken = if use_amq {
        Some(core::mem::take(&mut scratch.amq_sel))
    } else {
        None
    };
    let active_rows: Option<&[u32]> = amq_sel_taken.as_deref().or(sel);

    let mut delim_sel_buf = Vec::new();
    let active_rows = if let Some(lock) = &artifact.left_delim {
        let len = active_rows.map_or(probe_batch.raw_len, <[u32]>::len);
        delim_sel_buf.reserve(len);
        lock.with(|slot| -> Result<(), EngineError> {
            let dedup = slot.get_or_insert_with(|| {
                let left_schema: Vec<LogicalType> = probe_batch
                    .columns
                    .iter()
                    .map(|c| unwrap_dict_type(&c.logical_type))
                    .collect();
                LeftDelimDedup::new(&left_schema, table.seed)
            });
            for i in 0..len {
                let phys = active_rows.map_or(i, |s| s[i] as usize);
                if dedup.insert_if_new(probe_batch, phys, &spec.left_keys, &spec.null_eq)? {
                    delim_sel_buf.push(phys as u32);
                }
            }
            Ok(())
        })?;
        if delim_sel_buf.is_empty() {
            if let Some(buf) = amq_sel_taken {
                scratch.amq_sel = buf;
            }
            return Ok(());
        }
        Some(delim_sel_buf.as_slice())
    } else {
        active_rows
    };

    let active_len = active_rows.map_or(probe_batch.raw_len, <[u32]>::len);
    if spec.residual_expr.is_some() {
        let res = probe_batch_with_residual(
            artifact,
            probe_batch,
            active_rows,
            active_len,
            seq_counter,
            budget,
            out_batches,
        );
        if let Some(buf) = amq_sel_taken {
            scratch.amq_sel = buf;
        }
        return res;
    }

    // Hoisted vectorized fast path for single-key all-valid FlatI64 / FlatI32 probes.
    if spec.left_keys.len() == 1
        && artifact.left_delim.is_none()
        && matches!(
            kind,
            JoinKind::Inner
                | JoinKind::Left
                | JoinKind::Right
                | JoinKind::Full
                | JoinKind::Semi
                | JoinKind::Anti
        )
    {
        let key_col = &probe_batch.columns[spec.left_keys[0]];
        if key_col.is_fast_all_valid() {
            let handled = match (&key_col.logical_type, &key_col.data) {
                (LogicalType::Int64, ColumnData::FlatI64(keys)) if !table.build_key_is_date32 => {
                    probe_batch_i64_fast(
                        artifact,
                        probe_batch,
                        keys,
                        active_rows,
                        active_len,
                        seq_counter,
                        budget,
                        scratch,
                        out_batches,
                        |x| x,
                    )?
                }
                (LogicalType::Int32, ColumnData::FlatI32(keys)) if !table.build_key_is_date32 => {
                    probe_batch_i64_fast(
                        artifact,
                        probe_batch,
                        keys,
                        active_rows,
                        active_len,
                        seq_counter,
                        budget,
                        scratch,
                        out_batches,
                        i64::from,
                    )?
                }
                (LogicalType::Date32, ColumnData::FlatI32(keys)) if table.build_key_is_date32 => {
                    probe_batch_i64_fast(
                        artifact,
                        probe_batch,
                        keys,
                        active_rows,
                        active_len,
                        seq_counter,
                        budget,
                        scratch,
                        out_batches,
                        i64::from,
                    )?
                }
                _ => false,
            };
            if handled {
                if let Some(buf) = amq_sel_taken {
                    scratch.amq_sel = buf;
                }
                return Ok(());
            }
        }
    }

    let mut cand_rids: Vec<RowId> = Vec::with_capacity(8);

    match kind {
        JoinKind::Semi | JoinKind::Anti => {
            let mut kept = Vec::with_capacity(active_len);
            for i in 0..active_len {
                let phys = active_rows.map_or(i, |s| s[i] as usize);
                table.probe_row_matches(store, probe_batch, phys, spec, &mut cand_rids);
                let matched = !cand_rids.is_empty();
                if (kind == JoinKind::Semi) == matched {
                    kept.push(phys as u32);
                }
            }
            for chunk in kept.chunks(BATCH_SIZE) {
                let mut b = gather_to_owned_batch(probe_batch, chunk);
                b.batch_seq = *seq_counter;
                *seq_counter += 1;
                out_batches.push_back(b);
            }
            return Ok(());
        }
        JoinKind::Mark => {
            let mut left_idx = Vec::with_capacity(active_len);
            let mut marks = Vec::with_capacity(active_len);
            for i in 0..active_len {
                let phys = active_rows.map_or(i, |s| s[i] as usize);
                left_idx.push(phys as u32);
                table.probe_row_matches(store, probe_batch, phys, spec, &mut cand_rids);
                let m = if !cand_rids.is_empty() {
                    Some(true)
                } else if table.probe_mark_has_null_match(store, probe_batch, phys, spec, budget)? {
                    None
                } else {
                    Some(false)
                };
                marks.push(m);
            }
            for (idx_chunk, m_chunk) in left_idx.chunks(BATCH_SIZE).zip(marks.chunks(BATCH_SIZE)) {
                let mut out = gather_to_owned_batch(probe_batch, idx_chunk);
                out.columns.push(build_mark_column(m_chunk));
                out.batch_seq = *seq_counter;
                *seq_counter += 1;
                out_batches.push_back(out);
            }
            return Ok(());
        }
        _ => {}
    }

    let preserve_left = matches!(kind, JoinKind::Left | JoinKind::Full | JoinKind::Single);
    let mark_build = matches!(kind, JoinKind::Right | JoinKind::Full);
    let (mut out_l, mut out_r) = (
        Vec::with_capacity(BATCH_SIZE),
        Vec::with_capacity(BATCH_SIZE),
    );
    macro_rules! flush_pairs {
        () => {
            if !out_l.is_empty() {
                let b = materialize_join_chunk(
                    probe_batch,
                    &out_l,
                    store,
                    &out_r,
                    *seq_counter,
                    budget,
                )?;
                *seq_counter += 1;
                out_batches.push_back(b);
                out_l.clear();
                out_r.clear();
            }
        };
    }

    for i in 0..active_len {
        let phys = active_rows.map_or(i, |s| s[i] as usize);
        table.probe_row_matches(store, probe_batch, phys, spec, &mut cand_rids);
        if cand_rids.is_empty() {
            if preserve_left {
                out_l.push(phys as u32);
                out_r.push(None);
                if out_l.len() >= BATCH_SIZE {
                    flush_pairs!();
                }
            }
            continue;
        }
        if kind == JoinKind::Single && cand_rids.len() > 1 {
            return Err(EngineError::CardinalityViolation(
                "single join matched more than one build row",
            ));
        }
        for &rid in &cand_rids {
            if mark_build {
                table.mark_matched(rid);
            }
            out_l.push(phys as u32);
            out_r.push(Some(rid));
            if out_l.len() >= BATCH_SIZE {
                flush_pairs!();
            }
        }
    }
    flush_pairs!();
    if let Some(buf) = amq_sel_taken {
        scratch.amq_sel = buf;
    }
    Ok(())
}

/// Emits unmatched build rows NULL-padded on the left for `Right` / `Full` joins.
pub(crate) fn collect_unmatched_build_batches(
    artifact: &JoinBuildArtifact,
    left_schema: &[LogicalType],
    seq_counter: &mut u64,
    budget: Option<&Arc<dyn BudgetAccount>>,
) -> Result<Vec<OwnedBatch>, EngineError> {
    if !matches!(artifact.spec.kind, JoinKind::Right | JoinKind::Full) {
        return Ok(Vec::new());
    }
    let unmatched: Vec<RowId> = (0..artifact.store.len())
        .map(|r| RowId(r as u32))
        .filter(|&rid| !artifact.table.is_matched(rid))
        .collect();
    let mut out = Vec::new();
    for chunk in unmatched.chunks(BATCH_SIZE) {
        out.push(build_null_left_batch(
            left_schema,
            &artifact.store,
            chunk,
            *seq_counter,
            budget,
        )?);
        *seq_counter += 1;
    }
    Ok(out)
}

pub(crate) fn build_null_left_batch(
    left_schema: &[LogicalType],
    right_store: &RowBlockStore,
    right_rids: &[RowId],
    batch_seq: u64,
    budget: Option<&Arc<dyn BudgetAccount>>,
) -> Result<OwnedBatch, EngineError> {
    let n = right_rids.len();
    let mut out = VectorBatch {
        columns: Vec::with_capacity(left_schema.len() + right_store.schema().len()),
        sel: None,
        raw_len: n,
        batch_seq,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    append_null_cols(&mut out, left_schema);
    out.columns.extend(
        right_store
            .gather_to_batch(right_rids, batch_seq, budget)?
            .columns,
    );
    Ok(out)
}

// ============================================================================
// PipelineGraph Integration: HashJoinBuildSink, HashJoinProbeOp, RightEmitSource
// ============================================================================

/// [`PipelineSink`] building a [`JoinBuildArtifact`] (backed by [`RowBlockStore`] +
/// `JoinHashTable`) and optionally publishing a 4-tier [`DynamicFilter`] into a
/// [`DynamicFilterSlot`] before probe stages start.
pub struct HashJoinBuildSink {
    spec: JoinSpec,
    dyn_filter_slot: Option<Arc<DynamicFilterSlot>>,
}

impl HashJoinBuildSink {
    /// Creates a new [`HashJoinBuildSink`] for `spec`.
    #[inline]
    #[must_use]
    pub const fn new(spec: JoinSpec) -> Self {
        Self {
            spec,
            dyn_filter_slot: None,
        }
    }

    /// Attaches a [`DynamicFilterSlot`] that receives the 4-tier build [`DynamicFilter`] once
    /// the build barrier completes.
    #[inline]
    #[must_use]
    pub fn with_dynamic_filter_slot(mut self, slot: Arc<DynamicFilterSlot>) -> Self {
        self.dyn_filter_slot = Some(slot);
        self
    }
}

struct BuildWorker {
    batches: Vec<OwnedBatch>,
    res: MemoryReservation,
}

impl WorkerSink for BuildWorker {
    fn consume_borrowed(
        &mut self,
        batch: &VectorBatch<'_>,
        ctx: &SinkContext<'_>,
    ) -> Result<bool, EngineError> {
        if batch.is_empty() {
            return Ok(false);
        }
        let owned = batch
            .clone()
            .into_owned_with_budget(Some(ctx.budget_acct))
            .ok_or(EngineError::OutOfMemory)?;
        self.consume_owned(owned, ctx)
    }

    fn consume_owned(
        &mut self,
        batch: OwnedBatch,
        _ctx: &SinkContext<'_>,
    ) -> Result<bool, EngineError> {
        if !batch.is_empty() {
            self.res
                .track_add(super::super::budget::estimate_batch_untracked_bytes(&batch))?;
            self.batches.push(batch);
        }
        Ok(false)
    }

    fn into_any(self: Box<Self>) -> Box<dyn Any + Send> {
        self
    }
}

impl PipelineSink for HashJoinBuildSink {
    #[inline]
    fn name(&self) -> &'static str {
        "HashJoinBuild"
    }

    #[inline]
    fn worker_mem_floor(&self) -> usize {
        DEFAULT_SPILL_FLOOR_BYTES
    }

    fn validate_schema(&self, schema: &[LogicalType]) -> Result<(), EngineError> {
        if self.spec.left_keys.is_empty() || self.spec.left_keys.len() != self.spec.right_keys.len()
        {
            return Err(EngineError::InvalidPlan(
                "join keys must be non-empty and have equal length on left and right",
            ));
        }
        for &rc in &self.spec.right_keys {
            super::super::check_col(rc, schema.len())?;
        }
        Ok(())
    }

    fn new_worker(
        &self,
        _schema: &[LogicalType],
        ctx: &SinkContext<'_>,
    ) -> Result<Box<dyn WorkerSink>, EngineError> {
        Ok(Box::new(BuildWorker {
            batches: Vec::new(),
            res: ctx.budget.register_pinned_reservation(),
        }))
    }

    fn finalize(
        &self,
        workers: Vec<Box<dyn WorkerSink>>,
        schema: &[LogicalType],
        ctx: &SinkContext<'_>,
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
        _out_sink: &mut dyn BatchSink,
    ) -> Result<Option<StageArtifact>, EngineError> {
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        let flat_schema: Vec<LogicalType> = schema.iter().map(unwrap_dict_type).collect();
        let mut pinned_res = ctx.budget.register_pinned_reservation();

        let mut all_batches = Vec::new();
        for w in workers {
            if let Ok(bw) = w.into_any().downcast::<BuildWorker>() {
                all_batches.extend(bw.batches);
                drop(bw.res);
            }
        }
        all_batches.sort_by_key(VectorBatch::seq);
        let refs: Vec<&VectorBatch<'_>> = all_batches.iter().collect();
        let store = RowBlockStore::from_batches_parallel(
            RowLayout::new(&flat_schema),
            &refs,
            Some(exec),
            Some(cancel),
            |bytes| pinned_res.set_usage(bytes),
        )?;
        drop(all_batches);

        let allow_df = matches!(
            self.spec.kind,
            JoinKind::Inner | JoinKind::Right | JoinKind::Semi
        ) && !self.spec.key_null_eq(0);
        let want_df =
            allow_df && (self.spec.dynamic_filter.enabled || self.dyn_filter_slot.is_some());
        let (table, df_opt) =
            JoinHashTable::build(&store, &self.spec, ctx.hash_seed, want_df, Some(exec))?;
        pinned_res.set_usage(
            store
                .estimated_bytes()
                .saturating_add(table.index_memory_bytes()),
        )?;

        let df_arc = df_opt.map(Arc::new);
        if allow_df && let (Some(slot), Some(df)) = (&self.dyn_filter_slot, &df_arc) {
            slot.publish_filters(vec![Arc::clone(df)]);
        }
        Ok(Some(StageArtifact::Custom(Arc::new(JoinBuildArtifact {
            store,
            table,
            spec: self.spec.clone(),
            build_schema: flat_schema,
            dynamic_filter: df_arc,
            left_delim: (self.spec.kind == JoinKind::LeftDelim).then(|| SyncLock::new(None)),
            _pinned_res: pinned_res,
        }))))
    }
}

/// Push-based probe [`PushOperator`] streaming probe batches against a finalized
/// [`JoinBuildArtifact`].
pub struct HashJoinProbeOp {
    artifact: Arc<JoinBuildArtifact>,
    gate: SelectivityGate,
    scratch: ProbeScratch,
    queued: VecDeque<OwnedBatch>,
    next_seq: u64,
    budget: Option<Arc<dyn BudgetAccount>>,
}

impl HashJoinProbeOp {
    /// Creates a new [`HashJoinProbeOp`] probing `artifact`.
    #[inline]
    #[must_use]
    pub fn new(artifact: Arc<JoinBuildArtifact>) -> Self {
        Self {
            artifact,
            gate: SelectivityGate::new(),
            scratch: ProbeScratch::default(),
            queued: VecDeque::new(),
            next_seq: 0,
            budget: None,
        }
    }

    /// Attaches an optional [`BudgetAccount`] for output string/variant backing buffers.
    #[inline]
    #[must_use]
    pub fn with_budget(mut self, budget: Arc<dyn BudgetAccount>) -> Self {
        self.budget = Some(budget);
        self
    }
}

impl PushOperator for HashJoinProbeOp {
    #[inline]
    fn name(&self) -> &'static str {
        "HashJoinProbe"
    }

    fn try_execute_borrowed(
        &mut self,
        batch: &VectorBatch<'_>,
        output: &mut Option<OwnedBatch>,
        _cancel: &dyn CancelToken,
    ) -> Option<Result<OpStatus, EngineError>> {
        if let Err(e) = probe_batch_into_chunks_with_scratch(
            &self.artifact,
            batch,
            &mut self.gate,
            &mut self.next_seq,
            self.budget.as_ref(),
            &mut self.scratch,
            &mut self.queued,
        ) {
            return Some(Err(e));
        }
        *output = self.queued.pop_front();
        Some(Ok(if self.queued.is_empty() {
            OpStatus::NeedMoreInput
        } else {
            OpStatus::HaveMoreOutput
        }))
    }

    fn execute(
        &mut self,
        input: Option<OwnedBatch>,
        output: &mut Option<OwnedBatch>,
    ) -> Result<OpStatus, EngineError> {
        if let Some(batch) = input {
            probe_batch_into_chunks_with_scratch(
                &self.artifact,
                &batch,
                &mut self.gate,
                &mut self.next_seq,
                self.budget.as_ref(),
                &mut self.scratch,
                &mut self.queued,
            )?;
        }
        *output = self.queued.pop_front();
        Ok(if self.queued.is_empty() {
            OpStatus::NeedMoreInput
        } else {
            OpStatus::HaveMoreOutput
        })
    }

    fn finish(&mut self, output: &mut Option<OwnedBatch>) -> Result<OpStatus, EngineError> {
        *output = self.queued.pop_front();
        Ok(if self.queued.is_empty() {
            OpStatus::Finished
        } else {
            OpStatus::HaveMoreOutput
        })
    }
}

/// Parallel [`MorselSource`] emitting unmatched build rows (NULL-padded on the left) after a
/// `Right` or `Full` join probe stage finishes.
pub struct HashJoinRightEmitSource {
    artifact: Arc<JoinBuildArtifact>,
    left_schema: Vec<LogicalType>,
    out_schema: Vec<LogicalType>,
    next_chunk: AtomicUsize,
    num_chunks: usize,
    budget: Option<Arc<dyn BudgetAccount>>,
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<HashJoinRightEmitSource>();
};

impl HashJoinRightEmitSource {
    /// Creates a [`HashJoinRightEmitSource`] scanning `artifact`'s unmatched build rows.
    #[must_use]
    pub fn new(artifact: Arc<JoinBuildArtifact>, left_schema: Vec<LogicalType>) -> Self {
        let mut out_schema: Vec<LogicalType> = left_schema.iter().map(unwrap_dict_type).collect();
        out_schema.extend(artifact.build_schema.iter().cloned());
        let num_chunks = if matches!(artifact.spec.kind, JoinKind::Right | JoinKind::Full) {
            artifact.store.len().div_ceil(BATCH_SIZE)
        } else {
            0
        };
        Self {
            artifact,
            left_schema,
            out_schema,
            next_chunk: AtomicUsize::new(0),
            num_chunks,
            budget: None,
        }
    }

    /// Attaches an optional [`BudgetAccount`] for materialized string/variant backing buffers.
    #[inline]
    #[must_use]
    pub fn with_budget(mut self, budget: Arc<dyn BudgetAccount>) -> Self {
        self.budget = Some(budget);
        self
    }
}

impl MorselSource<'static> for HashJoinRightEmitSource {
    type Morsel = Option<usize>;
    type WorkerState = Vec<RowId>;

    #[inline]
    fn schema(&self) -> &[LogicalType] {
        &self.out_schema
    }

    #[inline]
    fn suggested_parallelism(&self) -> usize {
        self.num_chunks.max(1)
    }

    #[inline]
    fn claim_morsel(&self) -> Option<Self::Morsel> {
        let idx = self.next_chunk.fetch_add(1, Ordering::Relaxed);
        (idx < self.num_chunks).then_some(Some(idx))
    }

    #[inline]
    fn new_worker_state(&self) -> Self::WorkerState {
        Vec::with_capacity(BATCH_SIZE)
    }

    fn next_batch(
        &self,
        morsel: &mut Self::Morsel,
        rids: &mut Self::WorkerState,
        out: &mut VectorBatch<'static>,
        cancel: &dyn CancelToken,
    ) -> Result<bool, EngineError> {
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        let Some(chunk_idx) = morsel.take() else {
            return Ok(false);
        };
        let start = chunk_idx * BATCH_SIZE;
        let end = (start + BATCH_SIZE).min(self.artifact.store.len());
        rids.clear();
        for r in start..end {
            let rid = RowId(r as u32);
            if !self.artifact.table.is_matched(rid) {
                rids.push(rid);
            }
        }
        if rids.is_empty() {
            return Ok(false);
        }
        *out = build_null_left_batch(
            &self.left_schema,
            &self.artifact.store,
            rids,
            chunk_idx as u64,
            self.budget.as_ref(),
        )?;
        Ok(true)
    }
}
