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
use crate::model::columnar::hash::{hash_numeric_i64, hash_string_view, mix64};
use crate::model::columnar::{
    BATCH_SIZE, BudgetAccount, ColumnData, ColumnVector, DynamicFilter, DynamicFilterSlot,
    LogicalType, OwnedBatch, SelectivityGate, ValidityBitmap, VectorBatch,
};

use super::super::EngineError;
use super::super::budget::{DEFAULT_SPILL_FLOOR_BYTES, MemoryReservation};
use super::super::eval_ops::{extract_col_bool, hash_batch_key_cols};
use super::super::filter::eval_expr_arena;
use super::super::pipeline::{
    BatchSink, OpStatus, PipelineSink, PushOperator, SinkContext, StageArtifact, WorkerSink,
};
use super::super::row_store::{RowBlockStore, RowId, RowLayout};
use super::super::sort::{col_row_is_null, gather_to_owned_batch_ex, push_default_slot};
use super::super::unwrap_dict_type;
use super::table::{
    BuildKeyStats, InlinePayloadLayout, JoinHashTable, JoinTableKind, PerfectArrayTable,
    PerfectLayout, PrimaryIndex, StrKeyEntry, UnchainedPayload, UnchainedTable, bloom_tag,
};
use crate::model::columnar::MorselSource;

#[inline]
fn allows_dynamic_filter(spec: &JoinSpec) -> bool {
    matches!(
        spec.kind,
        JoinKind::Inner | JoinKind::Right | JoinKind::Semi
    ) && !spec.key_null_eq(0)
}

#[inline]
fn track_i64_key_col(spec: &JoinSpec, schema: &[LogicalType]) -> Option<usize> {
    (spec.right_keys.len() == 1
        && !spec.key_null_eq(0)
        && matches!(
            unwrap_dict_type(&schema[spec.right_keys[0]]),
            LogicalType::Int32 | LogicalType::Int64
        ))
    .then_some(spec.right_keys[0])
}

/// Shared immutable build-side artifact published into [`super::super::ArtifactStore`] by
/// [`HashJoinBuildSink`] and consumed lock-free by parallel [`HashJoinProbeOp`]s and
/// [`HashJoinRightEmitSource`].
pub struct JoinBuildArtifact {
    pub(crate) store: RowBlockStore,
    pub(crate) table: JoinHashTable,
    pub(crate) spec: JoinSpec,
    pub(crate) build_schema: Vec<LogicalType>,
    pub(crate) dynamic_filter: Option<Arc<DynamicFilter>>,
    pub(crate) df_pushed_to_scan: bool,
    pub(crate) left_delim: Option<SyncLock<Option<LeftDelimDedup>>>,
    pub(crate) _pinned_res: MemoryReservation,
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<JoinBuildArtifact>();
};

impl JoinBuildArtifact {
    crate::model::ref_getters! {
        /// Returns the number of rows stored on the build side.
        fn build_rows -> usize = |s| s.table.total_build_rows;
        /// Returns the 4-tier [`DynamicFilter`] built from this build side, if enabled.
        fn dynamic_filter -> Option<&Arc<DynamicFilter>> = |s| s.dynamic_filter.as_ref();
        /// Returns the build side's logical schema.
        fn build_schema -> &[LogicalType] = |s| &s.build_schema;
    }

    /// Returns which hash table strategy (`PerfectArray` or `Unchained`) was selected.
    #[inline]
    #[must_use]
    pub const fn table_kind(&self) -> JoinTableKind {
        self.table.kind()
    }

    /// Returns the [`JoinSpec`] used to build this artifact.
    #[inline]
    #[must_use]
    pub const fn spec(&self) -> &JoinSpec {
        &self.spec
    }

    /// Shared builder used by both [`Self::build_from_batches`] and [`HashJoinBuildSink::finalize`].
    #[allow(clippy::too_many_arguments)]
    fn build_from_batch_refs(
        refs: &[&VectorBatch<'_>],
        flat_schema: Vec<LogicalType>,
        spec: &JoinSpec,
        seed: u64,
        want_df: bool,
        precomputed_stats: Option<&BuildKeyStats>,
        mut res: MemoryReservation,
        exec: Option<&dyn Executor>,
        cancel: Option<&dyn CancelToken>,
        df_pushed_to_scan: bool,
    ) -> Result<(Self, Option<Arc<DynamicFilter>>), EngineError> {
        let (store, table, df_opt) = if let Some(st) = precomputed_stats
            && let Some(layout) =
                JoinHashTable::can_build_inline_from_batches(&flat_schema, spec, st)
            && layout.matches_batches(refs)
        {
            let (table, df_opt) = JoinHashTable::build_inline_from_batches(
                refs, layout, st, spec, seed, want_df, exec, cancel,
            )?;
            res.set_usage(table.index_memory_bytes())?;
            (
                RowBlockStore::new(RowLayout::new(&flat_schema)),
                table,
                df_opt,
            )
        } else {
            let store = RowBlockStore::from_batches_parallel(
                RowLayout::new(&flat_schema),
                refs,
                exec,
                cancel,
                |bytes| res.set_usage(bytes),
            )?;
            let (table, df_opt) = JoinHashTable::build_with_stats_and_batches(
                &store,
                Some(refs),
                spec,
                seed,
                want_df,
                exec,
                cancel,
                precomputed_stats,
            )?;
            res.set_usage(
                store
                    .estimated_bytes()
                    .saturating_add(table.index_memory_bytes()),
            )?;
            (store, table, df_opt)
        };
        let df_arc = df_opt.map(Arc::new);
        let art = Self {
            store,
            table,
            spec: spec.clone(),
            build_schema: flat_schema,
            dynamic_filter: df_arc.clone(),
            df_pushed_to_scan: df_pushed_to_scan && df_arc.is_some(),
            left_delim: (spec.kind == JoinKind::LeftDelim).then(|| SyncLock::new(None)),
            _pinned_res: res,
        };
        Ok((art, df_arc))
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
        let refs: Vec<&VectorBatch<'_>> = build_batches.iter().collect();
        let want_df = allows_dynamic_filter(spec) && spec.dynamic_filter.enabled;
        let track_kc = track_i64_key_col(spec, &flat_schema);
        let mut stats = BuildKeyStats::empty();
        if track_kc.is_some() {
            for &b in &refs {
                stats.record_batch(b, track_kc);
            }
        }
        let (art, _) = Self::build_from_batch_refs(
            &refs,
            flat_schema,
            spec,
            seed,
            want_df,
            track_kc.is_some().then_some(&stats),
            budget.register_pinned_reservation(),
            exec,
            None,
            false,
        )?;
        Ok(art)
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
    debug_assert!(!rows.is_empty() && rows.len() <= BATCH_SIZE);
    gather_to_owned_batch_ex(batch, rows, false)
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

#[inline]
fn attach_right_cols(
    left_batch: &VectorBatch<'_>,
    left_rows: &[u32],
    left_identity: bool,
    right_cols: Vec<ColumnVector<'static>>,
    batch_seq: u64,
) -> OwnedBatch {
    let mut left_part = gather_to_owned_batch_ex(left_batch, left_rows, left_identity);
    left_part.columns.extend(right_cols);
    left_part.batch_seq = batch_seq;
    left_part
}

/// Materializes a `(left_batch[left_rows], right_store[right_rows])` chunk.
#[inline]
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
    let right = right_store.gather_optional_to_batch(right_rows, batch_seq, budget)?;
    Ok(attach_right_cols(
        left_batch,
        left_rows,
        left_identity,
        right.columns,
        batch_seq,
    ))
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
    let right = right_store.gather_to_batch(right_rows, batch_seq, budget)?;
    Ok(attach_right_cols(
        left_batch,
        left_rows,
        left_identity,
        right.columns,
        batch_seq,
    ))
}

/// Reusable worker-local scratch buffers for [`HashJoinProbeOp`].
#[derive(Default)]
pub(crate) struct ProbeScratch {
    amq_sel: Vec<u32>,
    out_l: Vec<u32>,
    out_r: Vec<RowId>,
    out_r_opt: Vec<Option<RowId>>,
    out_pack8: Vec<(i64, u64)>,
    out_pack24: Vec<(i64, [u8; 24])>,
    out_nulls: Option<ValidityBitmap>,
}

const PROBE_CHUNK: usize = 64;

#[derive(Clone, Copy)]
enum IntKeySlice<'a> {
    I64(&'a [i64]),
    I32(&'a [i32]),
}

#[derive(Clone, Copy)]
enum InlineI64Entries<'a> {
    RowIds(&'a [(i64, RowId)]),
    Pack8(&'a [(i64, u64)], &'a InlinePayloadLayout),
    Pack24(&'a [(i64, [u8; 24])], &'a InlinePayloadLayout),
}

#[inline(never)]
fn flush_non_null_chunks(
    probe_batch: &VectorBatch<'_>,
    ident: bool,
    store: &RowBlockStore,
    budget: Option<&Arc<dyn BudgetAccount>>,
    out_l: &mut Vec<u32>,
    out_r: &mut Vec<RowId>,
    out_batches: &mut VecDeque<OwnedBatch>,
) -> Result<(), EngineError> {
    if out_l.is_empty() {
        return Ok(());
    }
    for (lc, rc) in out_l.chunks(BATCH_SIZE).zip(out_r.chunks(BATCH_SIZE)) {
        out_batches.push_back(materialize_join_chunk_non_null(
            probe_batch,
            lc,
            ident && out_l.len() <= BATCH_SIZE,
            store,
            rc,
            0,
            budget,
        )?);
    }
    out_l.clear();
    out_r.clear();
    Ok(())
}

#[inline(never)]
fn flush_opt_chunks(
    probe_batch: &VectorBatch<'_>,
    ident: bool,
    store: &RowBlockStore,
    budget: Option<&Arc<dyn BudgetAccount>>,
    out_l: &mut Vec<u32>,
    out_r_opt: &mut Vec<Option<RowId>>,
    out_batches: &mut VecDeque<OwnedBatch>,
) -> Result<(), EngineError> {
    if out_l.is_empty() {
        return Ok(());
    }
    out_batches.push_back(materialize_join_chunk_opt(
        probe_batch,
        out_l,
        ident,
        store,
        out_r_opt,
        0,
        budget,
    )?);
    out_l.clear();
    out_r_opt.clear();
    Ok(())
}

#[inline(never)]
fn flush_pack8_chunk(
    probe_batch: &VectorBatch<'_>,
    ident: bool,
    layout: &InlinePayloadLayout,
    out_l: &mut Vec<u32>,
    out_e: &mut Vec<(i64, u64)>,
    out_nulls: &mut Option<ValidityBitmap>,
    out_batches: &mut VecDeque<OwnedBatch>,
) {
    if out_l.is_empty() {
        return;
    }
    let bm = out_nulls.take();
    let right_cols = layout.materialize_pack8(out_e, bm.as_ref());
    out_batches.push_back(attach_right_cols(probe_batch, out_l, ident, right_cols, 0));
    out_l.clear();
    out_e.clear();
}

#[cold]
#[inline(never)]
fn flush_pack24_chunk(
    probe_batch: &VectorBatch<'_>,
    ident: bool,
    layout: &InlinePayloadLayout,
    out_l: &mut Vec<u32>,
    out_e: &mut Vec<(i64, [u8; 24])>,
    out_nulls: &mut Option<ValidityBitmap>,
    out_batches: &mut VecDeque<OwnedBatch>,
) {
    if out_l.is_empty() {
        return;
    }
    let bm = out_nulls.take();
    let right_cols = layout.materialize_pack24(out_e, bm.as_ref());
    out_batches.push_back(attach_right_cols(probe_batch, out_l, ident, right_cols, 0));
    out_l.clear();
    out_e.clear();
}

#[inline(never)]
fn flush_semi_anti_rows(
    probe_batch: &VectorBatch<'_>,
    active_rows: Option<&[u32]>,
    out_l: &mut Vec<u32>,
    out_batches: &mut VecDeque<OwnedBatch>,
) {
    let ident = active_rows.is_none() && out_l.len() == probe_batch.raw_len;
    for chunk in out_l.chunks(BATCH_SIZE) {
        out_batches.push_back(gather_to_owned_batch_ex(
            probe_batch,
            chunk,
            ident && out_l.len() <= BATCH_SIZE,
        ));
    }
    out_l.clear();
}

#[inline(always)]
fn prefetch_read<T>(ptr: *const T) {
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    // SAFETY: `prfm pldl1keep` is a non-faulting read prefetch hint with no side effects.
    unsafe {
        core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) ptr, options(nostack, readonly, preserves_flags));
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    // SAFETY: `_mm_prefetch` is a non-faulting read prefetch hint on baseline x86_64 SSE.
    unsafe {
        core::arch::x86_64::_mm_prefetch(ptr.cast::<i8>(), core::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(not(any(
        all(target_arch = "aarch64", not(miri)),
        all(target_arch = "x86_64", not(miri))
    )))]
    let _ = ptr;
}

/// Tiny chunk loader widening `FlatI32` -> `i64` (or loading `FlatI64`) into stack registers so
/// all downstream MLP hash-probe and `PerfectArray` cores share ONE non-generic `i64` body.
#[inline(always)]
fn load_i64_chunk(
    keys: IntKeySlice<'_>,
    active_rows: Option<&[u32]>,
    pos: usize,
    clen: usize,
    chunk_row: &mut [u32; PROBE_CHUNK],
    chunk_key: &mut [i64; PROBE_CHUNK],
) {
    match (keys, active_rows) {
        (IntKeySlice::I64(ks), None) => {
            for j in 0..clen {
                chunk_row[j] = (pos + j) as u32;
                chunk_key[j] = ks[pos + j];
            }
        }
        (IntKeySlice::I64(ks), Some(sel)) => {
            for j in 0..clen {
                let r = sel[pos + j];
                chunk_row[j] = r;
                chunk_key[j] = ks[r as usize];
            }
        }
        (IntKeySlice::I32(ks), None) => {
            for j in 0..clen {
                chunk_row[j] = (pos + j) as u32;
                chunk_key[j] = i64::from(ks[pos + j]);
            }
        }
        (IntKeySlice::I32(ks), Some(sel)) => {
            for j in 0..clen {
                let r = sel[pos + j];
                chunk_row[j] = r;
                chunk_key[j] = i64::from(ks[r as usize]);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn hash_and_prefetch_i64_chunk(
    keys: IntKeySlice<'_>,
    active_rows: Option<&[u32]>,
    pos: usize,
    clen: usize,
    seed: u64,
    shift: u32,
    dir: &[u64],
    chunk_row: &mut [u32; PROBE_CHUNK],
    chunk_key: &mut [i64; PROBE_CHUNK],
    chunk_slot: &mut [usize; PROBE_CHUNK],
    chunk_tag: &mut [u16; PROBE_CHUNK],
) {
    load_i64_chunk(keys, active_rows, pos, clen, chunk_row, chunk_key);
    for j in 0..clen {
        let h = hash_numeric_i64(chunk_key[j], seed);
        let slot = (h >> shift) as usize;
        chunk_slot[j] = slot;
        chunk_tag[j] = bloom_tag(h);
        if let Some(p) = dir.get(slot) {
            prefetch_read(p);
        }
        if let Some(p) = dir.get(slot + 1) {
            prefetch_read(p);
        }
    }
}

/// Hot non-generic `Inner` MLP probe for self-contained `InlinePack8` `(i64, u64)` tables.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn probe_unchained_i64_inner_pack8(
    probe_batch: &VectorBatch<'_>,
    keys: IntKeySlice<'_>,
    active_rows: Option<&[u32]>,
    active_len: usize,
    seed: u64,
    shift: u32,
    dir: &[u64],
    entries: &[(i64, u64)],
    layout: &InlinePayloadLayout,
    scratch: &mut ProbeScratch,
    out_batches: &mut VecDeque<OwnedBatch>,
) {
    scratch.out_l.clear();
    scratch.out_pack8.clear();
    scratch.out_nulls = None;
    let (mut chunk_row, mut chunk_key, mut chunk_slot, mut chunk_tag) = (
        [0u32; PROBE_CHUNK],
        [0i64; PROBE_CHUNK],
        [0usize; PROBE_CHUNK],
        [0u16; PROBE_CHUNK],
    );
    let (mut cand_row, mut cand_key, mut cand_slot, mut cand_start, mut cand_entry) = (
        [0u32; PROBE_CHUNK + 1],
        [0i64; PROBE_CHUNK + 1],
        [0usize; PROBE_CHUNK + 1],
        [0usize; PROBE_CHUNK + 1],
        [0u64; PROBE_CHUNK + 1],
    );
    let mut pos = 0usize;
    while pos < active_len {
        let clen = (active_len - pos).min(PROBE_CHUNK);
        hash_and_prefetch_i64_chunk(
            keys,
            active_rows,
            pos,
            clen,
            seed,
            shift,
            dir,
            &mut chunk_row,
            &mut chunk_key,
            &mut chunk_slot,
            &mut chunk_tag,
        );
        let mut n_cand = 0usize;
        for j in 0..clen {
            let slot = chunk_slot[j];
            let entry = dir[slot + 1];
            cand_row[n_cand] = chunk_row[j];
            cand_key[n_cand] = chunk_key[j];
            cand_slot[n_cand] = slot;
            cand_entry[n_cand] = entry;
            n_cand += usize::from((!entry & u64::from(chunk_tag[j])) == 0);
        }
        for c in 0..n_cand {
            let s = (dir[cand_slot[c]] >> 16) as usize;
            cand_start[c] = s;
            if let Some(p) = entries.get(s) {
                prefetch_read(p);
            }
        }
        for c in 0..n_cand {
            let (pk, s, e, prow) = (
                cand_key[c],
                cand_start[c],
                (cand_entry[c] >> 16) as usize,
                cand_row[c],
            );
            for &(k, p) in &entries[s..e] {
                if k == pk {
                    scratch.out_l.push(prow);
                    scratch.out_pack8.push((k, p));
                    if scratch.out_l.len() >= BATCH_SIZE {
                        flush_pack8_chunk(
                            probe_batch,
                            false,
                            layout,
                            &mut scratch.out_l,
                            &mut scratch.out_pack8,
                            &mut scratch.out_nulls,
                            out_batches,
                        );
                    }
                }
            }
        }
        pos += clen;
    }
    flush_pack8_chunk(
        probe_batch,
        false,
        layout,
        &mut scratch.out_l,
        &mut scratch.out_pack8,
        &mut scratch.out_nulls,
        out_batches,
    );
}

/// Hot non-generic `Inner`/`Right` MLP probe for `InlineI64` `(i64, RowId)` tables.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn probe_unchained_i64_inner_rids(
    artifact: &JoinBuildArtifact,
    probe_batch: &VectorBatch<'_>,
    keys: IntKeySlice<'_>,
    active_rows: Option<&[u32]>,
    active_len: usize,
    mark_build: bool,
    shift: u32,
    dir: &[u64],
    pairs: &[(i64, RowId)],
    budget: Option<&Arc<dyn BudgetAccount>>,
    scratch: &mut ProbeScratch,
    out_batches: &mut VecDeque<OwnedBatch>,
) -> Result<(), EngineError> {
    let (store, table) = (&artifact.store, &artifact.table);
    scratch.out_l.clear();
    scratch.out_r.clear();
    let (mut chunk_row, mut chunk_key, mut chunk_slot, mut chunk_tag) = (
        [0u32; PROBE_CHUNK],
        [0i64; PROBE_CHUNK],
        [0usize; PROBE_CHUNK],
        [0u16; PROBE_CHUNK],
    );
    let (mut cand_row, mut cand_key, mut cand_slot, mut cand_start, mut cand_entry) = (
        [0u32; PROBE_CHUNK + 1],
        [0i64; PROBE_CHUNK + 1],
        [0usize; PROBE_CHUNK + 1],
        [0usize; PROBE_CHUNK + 1],
        [0u64; PROBE_CHUNK + 1],
    );
    let mut pos = 0usize;
    while pos < active_len {
        let clen = (active_len - pos).min(PROBE_CHUNK);
        hash_and_prefetch_i64_chunk(
            keys,
            active_rows,
            pos,
            clen,
            table.seed,
            shift,
            dir,
            &mut chunk_row,
            &mut chunk_key,
            &mut chunk_slot,
            &mut chunk_tag,
        );
        let mut n_cand = 0usize;
        for j in 0..clen {
            let slot = chunk_slot[j];
            let entry = dir[slot + 1];
            cand_row[n_cand] = chunk_row[j];
            cand_key[n_cand] = chunk_key[j];
            cand_slot[n_cand] = slot;
            cand_entry[n_cand] = entry;
            n_cand += usize::from((!entry & u64::from(chunk_tag[j])) == 0);
        }
        for c in 0..n_cand {
            let s = (dir[cand_slot[c]] >> 16) as usize;
            cand_start[c] = s;
            if let Some(p) = pairs.get(s) {
                prefetch_read(p);
            }
        }
        for c in 0..n_cand {
            let (pk, s, e, prow) = (
                cand_key[c],
                cand_start[c],
                (cand_entry[c] >> 16) as usize,
                cand_row[c],
            );
            for &(k, rid) in &pairs[s..e] {
                if k == pk {
                    if mark_build {
                        table.mark_matched(rid);
                    }
                    scratch.out_l.push(prow);
                    scratch.out_r.push(rid);
                    if scratch.out_l.len() >= BATCH_SIZE {
                        flush_non_null_chunks(
                            probe_batch,
                            false,
                            store,
                            budget,
                            &mut scratch.out_l,
                            &mut scratch.out_r,
                            out_batches,
                        )?;
                    }
                }
            }
        }
        pos += clen;
    }
    flush_non_null_chunks(
        probe_batch,
        false,
        store,
        budget,
        &mut scratch.out_l,
        &mut scratch.out_r,
        out_batches,
    )
}

/// Outlined cold `Inner` MLP probe for 9..24 byte `InlinePack24` tables.
#[allow(clippy::too_many_arguments)]
#[cold]
#[inline(never)]
fn probe_unchained_i64_inner_pack24(
    probe_batch: &VectorBatch<'_>,
    keys: IntKeySlice<'_>,
    active_rows: Option<&[u32]>,
    active_len: usize,
    seed: u64,
    shift: u32,
    dir: &[u64],
    entries: &[(i64, [u8; 24])],
    layout: &InlinePayloadLayout,
    scratch: &mut ProbeScratch,
    out_batches: &mut VecDeque<OwnedBatch>,
) {
    scratch.out_l.clear();
    scratch.out_pack24.clear();
    scratch.out_nulls = None;
    let (mut chunk_row, mut chunk_key, mut chunk_slot, mut chunk_tag) = (
        [0u32; PROBE_CHUNK],
        [0i64; PROBE_CHUNK],
        [0usize; PROBE_CHUNK],
        [0u16; PROBE_CHUNK],
    );
    let (mut cand_row, mut cand_key, mut cand_slot, mut cand_start, mut cand_entry) = (
        [0u32; PROBE_CHUNK + 1],
        [0i64; PROBE_CHUNK + 1],
        [0usize; PROBE_CHUNK + 1],
        [0usize; PROBE_CHUNK + 1],
        [0u64; PROBE_CHUNK + 1],
    );
    let mut pos = 0usize;
    while pos < active_len {
        let clen = (active_len - pos).min(PROBE_CHUNK);
        hash_and_prefetch_i64_chunk(
            keys,
            active_rows,
            pos,
            clen,
            seed,
            shift,
            dir,
            &mut chunk_row,
            &mut chunk_key,
            &mut chunk_slot,
            &mut chunk_tag,
        );
        let mut n_cand = 0usize;
        for j in 0..clen {
            let slot = chunk_slot[j];
            let entry = dir[slot + 1];
            cand_row[n_cand] = chunk_row[j];
            cand_key[n_cand] = chunk_key[j];
            cand_slot[n_cand] = slot;
            cand_entry[n_cand] = entry;
            n_cand += usize::from((!entry & u64::from(chunk_tag[j])) == 0);
        }
        for c in 0..n_cand {
            let s = (dir[cand_slot[c]] >> 16) as usize;
            cand_start[c] = s;
            if let Some(p) = entries.get(s) {
                prefetch_read(p);
            }
        }
        for c in 0..n_cand {
            let (pk, s, e, prow) = (
                cand_key[c],
                cand_start[c],
                (cand_entry[c] >> 16) as usize,
                cand_row[c],
            );
            for &(k, p) in &entries[s..e] {
                if k == pk {
                    scratch.out_l.push(prow);
                    scratch.out_pack24.push((k, p));
                    if scratch.out_l.len() >= BATCH_SIZE {
                        flush_pack24_chunk(
                            probe_batch,
                            false,
                            layout,
                            &mut scratch.out_l,
                            &mut scratch.out_pack24,
                            &mut scratch.out_nulls,
                            out_batches,
                        );
                    }
                }
            }
        }
        pos += clen;
    }
    flush_pack24_chunk(
        probe_batch,
        false,
        layout,
        &mut scratch.out_l,
        &mut scratch.out_pack24,
        &mut scratch.out_nulls,
        out_batches,
    );
}

/// Outlined non-generic `Semi`/`Anti` MLP probe shared across all 3 `i64` unchained payloads.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn probe_unchained_i64_semi_anti(
    probe_batch: &VectorBatch<'_>,
    keys: IntKeySlice<'_>,
    active_rows: Option<&[u32]>,
    active_len: usize,
    is_semi: bool,
    seed: u64,
    shift: u32,
    dir: &[u64],
    payload: InlineI64Entries<'_>,
    scratch: &mut ProbeScratch,
    out_batches: &mut VecDeque<OwnedBatch>,
) {
    scratch.out_l.clear();
    let (mut chunk_row, mut chunk_key, mut chunk_slot, mut chunk_tag, mut chunk_entry) = (
        [0u32; PROBE_CHUNK],
        [0i64; PROBE_CHUNK],
        [0usize; PROBE_CHUNK],
        [0u16; PROBE_CHUNK],
        [0u64; PROBE_CHUNK],
    );
    let (mut cand_idx, mut cand_start) = ([0u8; PROBE_CHUNK + 1], [0usize; PROBE_CHUNK + 1]);
    let mut pos = 0usize;
    while pos < active_len {
        let clen = (active_len - pos).min(PROBE_CHUNK);
        hash_and_prefetch_i64_chunk(
            keys,
            active_rows,
            pos,
            clen,
            seed,
            shift,
            dir,
            &mut chunk_row,
            &mut chunk_key,
            &mut chunk_slot,
            &mut chunk_tag,
        );
        let mut n_cand = 0usize;
        for j in 0..clen {
            let entry = dir[chunk_slot[j] + 1];
            chunk_entry[j] = entry;
            cand_idx[n_cand] = j as u8;
            n_cand += usize::from((!entry & u64::from(chunk_tag[j])) == 0);
        }
        for c in 0..n_cand {
            let j = cand_idx[c] as usize;
            let s = (dir[chunk_slot[j]] >> 16) as usize;
            cand_start[c] = s;
            match payload {
                InlineI64Entries::RowIds(ps) => {
                    if let Some(p) = ps.get(s) {
                        prefetch_read(p);
                    }
                }
                InlineI64Entries::Pack8(ps, _) => {
                    if let Some(p) = ps.get(s) {
                        prefetch_read(p);
                    }
                }
                InlineI64Entries::Pack24(ps, _) => {
                    if let Some(p) = ps.get(s) {
                        prefetch_read(p);
                    }
                }
            }
        }
        let mut hit_mask = 0u64;
        for c in 0..n_cand {
            let j = cand_idx[c] as usize;
            let (pk, s, e) = (chunk_key[j], cand_start[c], (chunk_entry[j] >> 16) as usize);
            let found = match payload {
                InlineI64Entries::RowIds(ps) => ps[s..e].iter().any(|&(k, _)| k == pk),
                InlineI64Entries::Pack8(ps, _) => ps[s..e].iter().any(|&(k, _)| k == pk),
                InlineI64Entries::Pack24(ps, _) => ps[s..e].iter().any(|&(k, _)| k == pk),
            };
            if found {
                hit_mask |= 1u64 << j;
            }
        }
        let valid_mask = if clen == 64 {
            u64::MAX
        } else {
            (1u64 << clen) - 1
        };
        let mut emit_mask = if is_semi { hit_mask } else { !hit_mask } & valid_mask;
        while emit_mask != 0 {
            let j = emit_mask.trailing_zeros() as usize;
            scratch.out_l.push(chunk_row[j]);
            emit_mask &= emit_mask - 1;
        }
        pos += clen;
    }
    flush_semi_anti_rows(probe_batch, active_rows, &mut scratch.out_l, out_batches);
}

/// Outlined non-generic `Left`/`Full` MLP probe shared across all 3 `i64` unchained payloads.
#[allow(clippy::too_many_arguments)]
#[cold]
#[inline(never)]
fn probe_unchained_i64_left_full(
    artifact: &JoinBuildArtifact,
    probe_batch: &VectorBatch<'_>,
    keys: IntKeySlice<'_>,
    active_rows: Option<&[u32]>,
    active_len: usize,
    mark_build: bool,
    shift: u32,
    dir: &[u64],
    payload: InlineI64Entries<'_>,
    budget: Option<&Arc<dyn BudgetAccount>>,
    scratch: &mut ProbeScratch,
    out_batches: &mut VecDeque<OwnedBatch>,
) -> Result<(), EngineError> {
    let (store, table) = (&artifact.store, &artifact.table);
    scratch.out_l.clear();
    scratch.out_r_opt.clear();
    scratch.out_pack8.clear();
    scratch.out_pack24.clear();
    scratch.out_nulls = None;
    let (mut chunk_row, mut chunk_key, mut chunk_slot, mut chunk_tag, mut chunk_entry) = (
        [0u32; PROBE_CHUNK],
        [0i64; PROBE_CHUNK],
        [0usize; PROBE_CHUNK],
        [0u16; PROBE_CHUNK],
        [0u64; PROBE_CHUNK],
    );
    let (mut cand_idx, mut cand_start) = ([0u8; PROBE_CHUNK + 1], [0usize; PROBE_CHUNK + 1]);
    let mut all_1to1 = active_rows.is_none();
    let mut pos = 0usize;

    macro_rules! flush_left {
        ($ident:expr) => {
            match payload {
                InlineI64Entries::RowIds(_) => flush_opt_chunks(
                    probe_batch,
                    $ident,
                    store,
                    budget,
                    &mut scratch.out_l,
                    &mut scratch.out_r_opt,
                    out_batches,
                )?,
                InlineI64Entries::Pack8(_, layout) => flush_pack8_chunk(
                    probe_batch,
                    $ident,
                    layout,
                    &mut scratch.out_l,
                    &mut scratch.out_pack8,
                    &mut scratch.out_nulls,
                    out_batches,
                ),
                InlineI64Entries::Pack24(_, layout) => flush_pack24_chunk(
                    probe_batch,
                    $ident,
                    layout,
                    &mut scratch.out_l,
                    &mut scratch.out_pack24,
                    &mut scratch.out_nulls,
                    out_batches,
                ),
            }
        };
    }

    while pos < active_len {
        let clen = (active_len - pos).min(PROBE_CHUNK);
        hash_and_prefetch_i64_chunk(
            keys,
            active_rows,
            pos,
            clen,
            table.seed,
            shift,
            dir,
            &mut chunk_row,
            &mut chunk_key,
            &mut chunk_slot,
            &mut chunk_tag,
        );
        let mut bloom_mask = 0u64;
        let mut n_cand = 0usize;
        for j in 0..clen {
            let entry = dir[chunk_slot[j] + 1];
            chunk_entry[j] = entry;
            let hit = (!entry & u64::from(chunk_tag[j])) == 0;
            bloom_mask |= u64::from(hit) << j;
            cand_idx[n_cand] = j as u8;
            n_cand += usize::from(hit);
        }
        for &j_u8 in &cand_idx[..n_cand] {
            let j = j_u8 as usize;
            let s = (dir[chunk_slot[j]] >> 16) as usize;
            cand_start[j] = s;
            match payload {
                InlineI64Entries::RowIds(ps) => {
                    if let Some(p) = ps.get(s) {
                        prefetch_read(p);
                    }
                }
                InlineI64Entries::Pack8(ps, _) => {
                    if let Some(p) = ps.get(s) {
                        prefetch_read(p);
                    }
                }
                InlineI64Entries::Pack24(ps, _) => {
                    if let Some(p) = ps.get(s) {
                        prefetch_read(p);
                    }
                }
            }
        }
        for j in 0..clen {
            let (prow, mut matched) = (chunk_row[j], 0usize);
            macro_rules! maybe_flush {
                () => {
                    if scratch.out_l.len() >= BATCH_SIZE {
                        let ident = all_1to1
                            && pos + j + 1 == active_len
                            && scratch.out_l.len() == probe_batch.raw_len;
                        flush_left!(ident);
                        all_1to1 = false;
                    }
                };
            }
            if ((bloom_mask >> j) & 1) != 0 {
                let (s, e, pk) = (cand_start[j], (chunk_entry[j] >> 16) as usize, chunk_key[j]);
                match payload {
                    InlineI64Entries::RowIds(ps) => {
                        for &(k, rid) in &ps[s..e] {
                            if k == pk {
                                matched += 1;
                                all_1to1 &= matched == 1;
                                if mark_build {
                                    table.mark_matched(rid);
                                }
                                scratch.out_l.push(prow);
                                scratch.out_r_opt.push(Some(rid));
                                maybe_flush!();
                            }
                        }
                    }
                    InlineI64Entries::Pack8(ps, _) => {
                        for &(k, p) in &ps[s..e] {
                            if k == pk {
                                matched += 1;
                                all_1to1 &= matched == 1;
                                scratch.out_l.push(prow);
                                scratch.out_pack8.push((k, p));
                                if let Some(bm) = scratch.out_nulls.as_mut() {
                                    bm.push(true);
                                }
                                maybe_flush!();
                            }
                        }
                    }
                    InlineI64Entries::Pack24(ps, _) => {
                        for &(k, p) in &ps[s..e] {
                            if k == pk {
                                matched += 1;
                                all_1to1 &= matched == 1;
                                scratch.out_l.push(prow);
                                scratch.out_pack24.push((k, p));
                                if let Some(bm) = scratch.out_nulls.as_mut() {
                                    bm.push(true);
                                }
                                maybe_flush!();
                            }
                        }
                    }
                }
            }
            if matched == 0 {
                let row_pos = scratch.out_l.len();
                scratch.out_l.push(prow);
                match payload {
                    InlineI64Entries::RowIds(_) => scratch.out_r_opt.push(None),
                    InlineI64Entries::Pack8(_, _) => {
                        scratch.out_pack8.push((0, 0));
                        scratch
                            .out_nulls
                            .get_or_insert_with(|| ValidityBitmap::all_valid(row_pos))
                            .push(false);
                    }
                    InlineI64Entries::Pack24(_, _) => {
                        scratch.out_pack24.push((0, [0u8; 24]));
                        scratch
                            .out_nulls
                            .get_or_insert_with(|| ValidityBitmap::all_valid(row_pos))
                            .push(false);
                    }
                }
                maybe_flush!();
            }
        }
        pos += clen;
    }
    flush_left!(all_1to1 && scratch.out_l.len() == probe_batch.raw_len);
    Ok(())
}

/// Outlined non-generic `PerfectArray` probe core (widens `i32` via `load_i64_chunk`).
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn probe_perfect_i64_fast(
    artifact: &JoinBuildArtifact,
    probe_batch: &VectorBatch<'_>,
    perf: &PerfectArrayTable,
    keys: IntKeySlice<'_>,
    active_rows: Option<&[u32]>,
    active_len: usize,
    budget: Option<&Arc<dyn BudgetAccount>>,
    scratch: &mut ProbeScratch,
    out_batches: &mut VecDeque<OwnedBatch>,
) -> Result<bool, EngineError> {
    let (spec, store, table) = (&artifact.spec, &artifact.store, &artifact.table);
    let kind = spec.kind;
    let mark_build = matches!(kind, JoinKind::Right | JoinKind::Full);
    let (min_u, range_len) = (perf.min_key as u64, perf.range_len as u64);
    scratch.out_l.clear();
    scratch.out_r.clear();
    scratch.out_r_opt.clear();

    let (mut chunk_row, mut chunk_key) = ([0u32; PROBE_CHUNK], [0i64; PROBE_CHUNK]);
    match kind {
        JoinKind::Inner | JoinKind::Right => {
            let mut pos = 0usize;
            while pos < active_len {
                let clen = (active_len - pos).min(PROBE_CHUNK);
                load_i64_chunk(keys, active_rows, pos, clen, &mut chunk_row, &mut chunk_key);
                match &perf.layout {
                    PerfectLayout::DenseFull { row_ids } => {
                        for j in 0..clen {
                            let off = (chunk_key[j] as u64).wrapping_sub(min_u);
                            if off < range_len {
                                let rid = row_ids[off as usize];
                                if mark_build {
                                    table.mark_matched(rid);
                                }
                                scratch.out_l.push(chunk_row[j]);
                                scratch.out_r.push(rid);
                            }
                        }
                    }
                    PerfectLayout::UniqueSparse { present, row_ids } => {
                        for j in 0..clen {
                            let off = (chunk_key[j] as u64).wrapping_sub(min_u);
                            if off < range_len {
                                let idx = off as usize;
                                if (present[idx >> 6] & (1u64 << (idx & 63))) != 0 {
                                    let rid = row_ids[idx];
                                    if mark_build {
                                        table.mark_matched(rid);
                                    }
                                    scratch.out_l.push(chunk_row[j]);
                                    scratch.out_r.push(rid);
                                }
                            }
                        }
                    }
                    PerfectLayout::Multi { offsets, row_ids } => {
                        for j in 0..clen {
                            let off = (chunk_key[j] as u64).wrapping_sub(min_u);
                            if off < range_len {
                                let idx = off as usize;
                                for &rid in
                                    &row_ids[offsets[idx] as usize..offsets[idx + 1] as usize]
                                {
                                    if mark_build {
                                        table.mark_matched(rid);
                                    }
                                    scratch.out_l.push(chunk_row[j]);
                                    scratch.out_r.push(rid);
                                    if scratch.out_l.len() >= BATCH_SIZE {
                                        flush_non_null_chunks(
                                            probe_batch,
                                            false,
                                            store,
                                            budget,
                                            &mut scratch.out_l,
                                            &mut scratch.out_r,
                                            out_batches,
                                        )?;
                                    }
                                }
                            }
                        }
                    }
                }
                pos += clen;
            }
            let ident = !matches!(perf.layout, PerfectLayout::Multi { .. })
                && active_rows.is_none()
                && scratch.out_l.len() == probe_batch.raw_len;
            flush_non_null_chunks(
                probe_batch,
                ident,
                store,
                budget,
                &mut scratch.out_l,
                &mut scratch.out_r,
                out_batches,
            )?;
            Ok(true)
        }
        JoinKind::Semi | JoinKind::Anti => {
            probe_perfect_semi_anti(
                probe_batch,
                perf,
                keys,
                active_rows,
                active_len,
                kind == JoinKind::Semi,
                scratch,
                out_batches,
            );
            Ok(true)
        }
        JoinKind::Left | JoinKind::Full => {
            probe_perfect_left_full(
                artifact,
                probe_batch,
                perf,
                keys,
                active_rows,
                active_len,
                mark_build,
                budget,
                scratch,
                out_batches,
            )?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

#[allow(clippy::too_many_arguments)]
#[cold]
#[inline(never)]
fn probe_perfect_semi_anti(
    probe_batch: &VectorBatch<'_>,
    perf: &PerfectArrayTable,
    keys: IntKeySlice<'_>,
    active_rows: Option<&[u32]>,
    active_len: usize,
    want: bool,
    scratch: &mut ProbeScratch,
    out_batches: &mut VecDeque<OwnedBatch>,
) {
    let (min_u, range_len) = (perf.min_key as u64, perf.range_len as u64);
    let (mut chunk_row, mut chunk_key) = ([0u32; PROBE_CHUNK], [0i64; PROBE_CHUNK]);
    let mut pos = 0usize;
    while pos < active_len {
        let clen = (active_len - pos).min(PROBE_CHUNK);
        load_i64_chunk(keys, active_rows, pos, clen, &mut chunk_row, &mut chunk_key);
        for j in 0..clen {
            let off = (chunk_key[j] as u64).wrapping_sub(min_u);
            let hit = off < range_len
                && match &perf.layout {
                    PerfectLayout::DenseFull { .. } => true,
                    PerfectLayout::UniqueSparse { present, .. } => {
                        let idx = off as usize;
                        (present[idx >> 6] & (1u64 << (idx & 63))) != 0
                    }
                    PerfectLayout::Multi { offsets, .. } => {
                        let idx = off as usize;
                        offsets[idx] < offsets[idx + 1]
                    }
                };
            if hit == want {
                scratch.out_l.push(chunk_row[j]);
            }
        }
        pos += clen;
    }
    flush_semi_anti_rows(probe_batch, active_rows, &mut scratch.out_l, out_batches);
}

#[allow(clippy::too_many_arguments)]
#[cold]
#[inline(never)]
fn probe_perfect_left_full(
    artifact: &JoinBuildArtifact,
    probe_batch: &VectorBatch<'_>,
    perf: &PerfectArrayTable,
    keys: IntKeySlice<'_>,
    active_rows: Option<&[u32]>,
    active_len: usize,
    mark_build: bool,
    budget: Option<&Arc<dyn BudgetAccount>>,
    scratch: &mut ProbeScratch,
    out_batches: &mut VecDeque<OwnedBatch>,
) -> Result<(), EngineError> {
    let (store, table) = (&artifact.store, &artifact.table);
    let (mut chunk_row, mut chunk_key) = ([0u32; PROBE_CHUNK], [0i64; PROBE_CHUNK]);
    let mut all_1to1 = active_rows.is_none();
    let mut pos = 0usize;
    while pos < active_len {
        let clen = (active_len - pos).min(PROBE_CHUNK);
        load_i64_chunk(keys, active_rows, pos, clen, &mut chunk_row, &mut chunk_key);
        for j in 0..clen {
            let prow = chunk_row[j];
            let rids = perf.probe_i64(chunk_key[j]);
            if rids.is_empty() {
                scratch.out_l.push(prow);
                scratch.out_r_opt.push(None);
                if scratch.out_l.len() >= BATCH_SIZE {
                    flush_opt_chunks(
                        probe_batch,
                        false,
                        store,
                        budget,
                        &mut scratch.out_l,
                        &mut scratch.out_r_opt,
                        out_batches,
                    )?;
                    all_1to1 = false;
                }
            } else {
                all_1to1 &= rids.len() == 1;
                for &rid in rids {
                    if mark_build {
                        table.mark_matched(rid);
                    }
                    scratch.out_l.push(prow);
                    scratch.out_r_opt.push(Some(rid));
                    if scratch.out_l.len() >= BATCH_SIZE {
                        let ident = all_1to1
                            && pos + j + 1 == active_len
                            && scratch.out_l.len() == probe_batch.raw_len;
                        flush_opt_chunks(
                            probe_batch,
                            ident,
                            store,
                            budget,
                            &mut scratch.out_l,
                            &mut scratch.out_r_opt,
                            out_batches,
                        )?;
                        all_1to1 = false;
                    }
                }
            }
        }
        pos += clen;
    }
    flush_opt_chunks(
        probe_batch,
        all_1to1 && scratch.out_l.len() == probe_batch.raw_len,
        store,
        budget,
        &mut scratch.out_l,
        &mut scratch.out_r_opt,
        out_batches,
    )
}

/// Non-generic batch-level probe dispatcher for single-key all-valid `FlatI64`/`FlatI32` probe
/// keys without `residual_expr` or `LeftDelim`, routing hot/cold arms to compact outlined cores.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn probe_batch_i64_fast(
    artifact: &JoinBuildArtifact,
    probe_batch: &VectorBatch<'_>,
    keys: IntKeySlice<'_>,
    active_rows: Option<&[u32]>,
    active_len: usize,
    budget: Option<&Arc<dyn BudgetAccount>>,
    scratch: &mut ProbeScratch,
    out_batches: &mut VecDeque<OwnedBatch>,
) -> Result<bool, EngineError> {
    let (spec, table) = (&artifact.spec, &artifact.table);
    let kind = spec.kind;
    let mark_build = matches!(kind, JoinKind::Right | JoinKind::Full);

    match &table.primary {
        PrimaryIndex::Perfect(perf) => probe_perfect_i64_fast(
            artifact,
            probe_batch,
            perf,
            keys,
            active_rows,
            active_len,
            budget,
            scratch,
            out_batches,
        ),
        PrimaryIndex::Unchained(ut) => {
            let (seed, shift, dir) = (table.seed, ut.slot_shift, ut.dir.as_slice());
            let inline_kind = matches!(
                kind,
                JoinKind::Inner | JoinKind::Left | JoinKind::Semi | JoinKind::Anti
            );
            let entries_ref = match &ut.payload {
                UnchainedPayload::InlinePack8 { entries, layout } if inline_kind => {
                    if kind == JoinKind::Inner {
                        probe_unchained_i64_inner_pack8(
                            probe_batch,
                            keys,
                            active_rows,
                            active_len,
                            seed,
                            shift,
                            dir,
                            entries,
                            layout,
                            scratch,
                            out_batches,
                        );
                        return Ok(true);
                    }
                    InlineI64Entries::Pack8(entries, layout)
                }
                UnchainedPayload::InlineI64(pairs) => {
                    if matches!(kind, JoinKind::Inner | JoinKind::Right) {
                        probe_unchained_i64_inner_rids(
                            artifact,
                            probe_batch,
                            keys,
                            active_rows,
                            active_len,
                            mark_build,
                            shift,
                            dir,
                            pairs,
                            budget,
                            scratch,
                            out_batches,
                        )?;
                        return Ok(true);
                    }
                    InlineI64Entries::RowIds(pairs)
                }
                UnchainedPayload::InlinePack24 { entries, layout } if inline_kind => {
                    if kind == JoinKind::Inner {
                        probe_unchained_i64_inner_pack24(
                            probe_batch,
                            keys,
                            active_rows,
                            active_len,
                            seed,
                            shift,
                            dir,
                            entries,
                            layout,
                            scratch,
                            out_batches,
                        );
                        return Ok(true);
                    }
                    InlineI64Entries::Pack24(entries, layout)
                }
                _ => return Ok(false),
            };
            match kind {
                JoinKind::Semi | JoinKind::Anti => {
                    probe_unchained_i64_semi_anti(
                        probe_batch,
                        keys,
                        active_rows,
                        active_len,
                        kind == JoinKind::Semi,
                        seed,
                        shift,
                        dir,
                        entries_ref,
                        scratch,
                        out_batches,
                    );
                    Ok(true)
                }
                JoinKind::Left | JoinKind::Full => {
                    probe_unchained_i64_left_full(
                        artifact,
                        probe_batch,
                        keys,
                        active_rows,
                        active_len,
                        mark_build,
                        shift,
                        dir,
                        entries_ref,
                        budget,
                        scratch,
                        out_batches,
                    )?;
                    Ok(true)
                }
                _ => Ok(false),
            }
        }
    }
}

/// Vectorized 2-stage MLP `CHUNK = 64` probe for single-key `StringView` (`Utf8`/`Binary`)
/// against [`UnchainedPayload::InlineStr`], verifying inline strings (`<= 12 B`) directly in
/// registers without touching [`RowBlockStore`] and pre-filtering outline strings on 128-bit
/// `(len, prefix, hash)`.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn probe_batch_str_mlp(
    artifact: &JoinBuildArtifact,
    probe_batch: &VectorBatch<'_>,
    key_col: &ColumnVector<'_>,
    views: &[crate::model::columnar::StringView],
    buffers: &[crate::model::columnar::BufferBacking<'_>],
    active_rows: Option<&[u32]>,
    active_len: usize,
    ut: &UnchainedTable,
    entries: &[StrKeyEntry],
    budget: Option<&Arc<dyn BudgetAccount>>,
    scratch: &mut ProbeScratch,
    out_batches: &mut VecDeque<OwnedBatch>,
) -> Result<(), EngineError> {
    let (spec, store, table) = (&artifact.spec, &artifact.store, &artifact.table);
    let (kind, seed, shift, dir) = (spec.kind, table.seed, ut.slot_shift, ut.dir.as_slice());
    let mark_build = matches!(kind, JoinKind::Right | JoinKind::Full);
    let all_valid = key_col.is_fast_all_valid();

    scratch.out_l.clear();
    scratch.out_r.clear();
    scratch.out_r_opt.clear();

    let (mut chunk_row, mut chunk_lo, mut chunk_hi, mut chunk_slot, mut chunk_tag, mut chunk_entry) = (
        [0u32; PROBE_CHUNK],
        [0u64; PROBE_CHUNK],
        [0u64; PROBE_CHUNK],
        [0usize; PROBE_CHUNK],
        [0u16; PROBE_CHUNK],
        [0u64; PROBE_CHUNK],
    );
    let (mut cand_idx, mut cand_start) = ([0u8; PROBE_CHUNK + 1], [0usize; PROBE_CHUNK + 1]);
    let mut all_1to1 = active_rows.is_none();
    let mut pos = 0usize;

    #[inline(always)]
    fn str_entry_matches(
        ent: &StrKeyEntry,
        sv_lo: u64,
        sv_hi: u64,
        store: &RowBlockStore,
        probe_batch: &VectorBatch<'_>,
        prow: u32,
        spec: &JoinSpec,
    ) -> bool {
        ent.lo == sv_lo
            && ent.hi == sv_hi
            && ((sv_lo as u32) <= 12
                || store.eq_row_vs_batch_mapped(
                    ent.rid,
                    probe_batch,
                    prow as usize,
                    &spec.right_keys,
                    &spec.left_keys,
                    &spec.null_eq,
                    false,
                ))
    }

    while pos < active_len {
        let clen = (active_len - pos).min(PROBE_CHUNK);
        let mut valid_key_mask = 0u64;
        for j in 0..clen {
            let r = active_rows.map_or(pos + j, |s| s[pos + j] as usize);
            chunk_row[j] = r as u32;
            if all_valid || key_col.is_valid(r) {
                let sv = views[r];
                let h = hash_string_view(sv, buffers, seed);
                let (lo, hi) = if sv.is_inline() {
                    sv.words_u64()
                } else {
                    (sv.head_u64(), h)
                };
                let slot = (h >> shift) as usize;
                chunk_lo[j] = lo;
                chunk_hi[j] = hi;
                chunk_slot[j] = slot;
                chunk_tag[j] = bloom_tag(h);
                valid_key_mask |= 1u64 << j;
                if let Some(p) = dir.get(slot) {
                    prefetch_read(p);
                }
                if let Some(p) = dir.get(slot + 1) {
                    prefetch_read(p);
                }
            }
        }

        let mut bloom_mask = 0u64;
        let mut n_cand = 0usize;
        for j in 0..clen {
            if ((valid_key_mask >> j) & 1) == 0 {
                continue;
            }
            let entry = dir[chunk_slot[j] + 1];
            chunk_entry[j] = entry;
            let hit = (!entry & u64::from(chunk_tag[j])) == 0;
            bloom_mask |= u64::from(hit) << j;
            cand_idx[n_cand] = j as u8;
            n_cand += usize::from(hit);
        }
        for &j_u8 in &cand_idx[..n_cand] {
            let j = j_u8 as usize;
            let s = (dir[chunk_slot[j]] >> 16) as usize;
            cand_start[j] = s;
            if let Some(p) = entries.get(s) {
                prefetch_read(p);
            }
        }

        match kind {
            JoinKind::Inner | JoinKind::Right => {
                for &j_u8 in &cand_idx[..n_cand] {
                    let j = j_u8 as usize;
                    let (prow, lo, hi, s, e) = (
                        chunk_row[j],
                        chunk_lo[j],
                        chunk_hi[j],
                        cand_start[j],
                        (chunk_entry[j] >> 16) as usize,
                    );
                    for ent in &entries[s..e] {
                        if str_entry_matches(ent, lo, hi, store, probe_batch, prow, spec) {
                            if mark_build {
                                table.mark_matched(ent.rid);
                            }
                            scratch.out_l.push(prow);
                            scratch.out_r.push(ent.rid);
                            if scratch.out_l.len() >= BATCH_SIZE {
                                flush_non_null_chunks(
                                    probe_batch,
                                    false,
                                    store,
                                    budget,
                                    &mut scratch.out_l,
                                    &mut scratch.out_r,
                                    out_batches,
                                )?;
                            }
                        }
                    }
                }
            }
            JoinKind::Semi | JoinKind::Anti => {
                let mut hit_mask = 0u64;
                for &j_u8 in &cand_idx[..n_cand] {
                    let j = j_u8 as usize;
                    let (prow, lo, hi, s, e) = (
                        chunk_row[j],
                        chunk_lo[j],
                        chunk_hi[j],
                        cand_start[j],
                        (chunk_entry[j] >> 16) as usize,
                    );
                    if entries[s..e]
                        .iter()
                        .any(|ent| str_entry_matches(ent, lo, hi, store, probe_batch, prow, spec))
                    {
                        hit_mask |= 1u64 << j;
                    }
                }
                let full_mask = if clen == 64 {
                    u64::MAX
                } else {
                    (1u64 << clen) - 1
                };
                let mut emit_mask = if kind == JoinKind::Semi {
                    hit_mask
                } else {
                    !hit_mask
                } & full_mask;
                while emit_mask != 0 {
                    let j = emit_mask.trailing_zeros() as usize;
                    scratch.out_l.push(chunk_row[j]);
                    emit_mask &= emit_mask - 1;
                }
            }
            JoinKind::Left | JoinKind::Full => {
                for j in 0..clen {
                    let (prow, mut matched) = (chunk_row[j], 0usize);
                    if ((bloom_mask >> j) & 1) != 0 {
                        let (lo, hi, s, e) = (
                            chunk_lo[j],
                            chunk_hi[j],
                            cand_start[j],
                            (chunk_entry[j] >> 16) as usize,
                        );
                        for ent in &entries[s..e] {
                            if str_entry_matches(ent, lo, hi, store, probe_batch, prow, spec) {
                                matched += 1;
                                all_1to1 &= matched == 1;
                                if mark_build {
                                    table.mark_matched(ent.rid);
                                }
                                scratch.out_l.push(prow);
                                scratch.out_r_opt.push(Some(ent.rid));
                                if scratch.out_l.len() >= BATCH_SIZE {
                                    let ident = all_1to1
                                        && pos + j + 1 == active_len
                                        && scratch.out_l.len() == probe_batch.raw_len;
                                    flush_opt_chunks(
                                        probe_batch,
                                        ident,
                                        store,
                                        budget,
                                        &mut scratch.out_l,
                                        &mut scratch.out_r_opt,
                                        out_batches,
                                    )?;
                                    all_1to1 = false;
                                }
                            }
                        }
                    }
                    if matched == 0 {
                        scratch.out_l.push(prow);
                        scratch.out_r_opt.push(None);
                        if scratch.out_l.len() >= BATCH_SIZE {
                            flush_opt_chunks(
                                probe_batch,
                                false,
                                store,
                                budget,
                                &mut scratch.out_l,
                                &mut scratch.out_r_opt,
                                out_batches,
                            )?;
                            all_1to1 = false;
                        }
                    }
                }
            }
            _ => unreachable!(),
        }
        pos += clen;
    }

    match kind {
        JoinKind::Inner | JoinKind::Right => flush_non_null_chunks(
            probe_batch,
            false,
            store,
            budget,
            &mut scratch.out_l,
            &mut scratch.out_r,
            out_batches,
        ),
        JoinKind::Semi | JoinKind::Anti => {
            flush_semi_anti_rows(probe_batch, active_rows, &mut scratch.out_l, out_batches);
            Ok(())
        }
        JoinKind::Left | JoinKind::Full => flush_opt_chunks(
            probe_batch,
            all_1to1 && scratch.out_l.len() == probe_batch.raw_len,
            store,
            budget,
            &mut scratch.out_l,
            &mut scratch.out_r_opt,
            out_batches,
        ),
        _ => unreachable!(),
    }
}

/// Fast chunk hasher for multi-key / general probes, hoisting 2-key all-valid flat numeric and
/// `StringView` combinations while preserving bit-for-bit parity with `hash_batch_key_cols`.
#[inline]
fn hash_chunk_multikey(
    probe_batch: &VectorBatch<'_>,
    spec: &JoinSpec,
    seed: u64,
    all_keys_fast_valid: bool,
    chunk_row: &[u32; PROBE_CHUNK],
    clen: usize,
    out_hash: &mut [u64; PROBE_CHUNK],
) -> u64 {
    const MIX_C: u64 = 0x9e37_79b9_7f4a_7c15;
    if all_keys_fast_valid && spec.left_keys.len() == 2 {
        let c0 = &probe_batch.columns[spec.left_keys[0]];
        let c1 = &probe_batch.columns[spec.left_keys[1]];
        macro_rules! pair_hash {
            ($h0:expr, $h1:expr) => {{
                for j in 0..clen {
                    let r = chunk_row[j] as usize;
                    let a = ($h0)(r);
                    let b = ($h1)(r);
                    let h = mix64(seed ^ a.wrapping_add(MIX_C));
                    out_hash[j] = mix64(h ^ b.wrapping_add(MIX_C));
                }
                return if clen == 64 {
                    u64::MAX
                } else {
                    (1u64 << clen) - 1
                };
            }};
        }
        match (&c0.logical_type, &c0.data, &c1.logical_type, &c1.data) {
            (
                LogicalType::Int64,
                ColumnData::FlatI64(a),
                LogicalType::Int64,
                ColumnData::FlatI64(b),
            ) => pair_hash!(|r| hash_numeric_i64(a[r], seed), |r| hash_numeric_i64(
                b[r], seed
            )),
            (
                LogicalType::Int64,
                ColumnData::FlatI64(a),
                LogicalType::Int32,
                ColumnData::FlatI32(b),
            ) => pair_hash!(|r| hash_numeric_i64(a[r], seed), |r| hash_numeric_i64(
                i64::from(b[r]),
                seed
            )),
            (
                LogicalType::Int32,
                ColumnData::FlatI32(a),
                LogicalType::Int64,
                ColumnData::FlatI64(b),
            ) => pair_hash!(|r| hash_numeric_i64(i64::from(a[r]), seed), |r| {
                hash_numeric_i64(b[r], seed)
            }),
            (
                LogicalType::Int32,
                ColumnData::FlatI32(a),
                LogicalType::Int32,
                ColumnData::FlatI32(b),
            ) => pair_hash!(|r| hash_numeric_i64(i64::from(a[r]), seed), |r| {
                hash_numeric_i64(i64::from(b[r]), seed)
            }),
            (
                LogicalType::Utf8 | LogicalType::Binary,
                ColumnData::StringView {
                    views: va,
                    buffers: ba,
                },
                LogicalType::Int64,
                ColumnData::FlatI64(b),
            ) => pair_hash!(|r| hash_string_view(va[r], ba.as_slice(), seed), |r| {
                hash_numeric_i64(b[r], seed)
            }),
            (
                LogicalType::Int64,
                ColumnData::FlatI64(a),
                LogicalType::Utf8 | LogicalType::Binary,
                ColumnData::StringView {
                    views: vb,
                    buffers: bb,
                },
            ) => pair_hash!(|r| hash_numeric_i64(a[r], seed), |r| hash_string_view(
                vb[r],
                bb.as_slice(),
                seed
            )),
            (
                LogicalType::Utf8 | LogicalType::Binary,
                ColumnData::StringView {
                    views: va,
                    buffers: ba,
                },
                LogicalType::Utf8 | LogicalType::Binary,
                ColumnData::StringView {
                    views: vb,
                    buffers: bb,
                },
            ) => pair_hash!(|r| hash_string_view(va[r], ba.as_slice(), seed), |r| {
                hash_string_view(vb[r], bb.as_slice(), seed)
            }),
            _ => {}
        }
    }
    let mut valid_mask = 0u64;
    for j in 0..clen {
        let r = chunk_row[j] as usize;
        if !all_keys_fast_valid {
            let mut bad_null = false;
            for (ki, &lc) in spec.left_keys.iter().enumerate() {
                if !spec.key_null_eq(ki) && col_row_is_null(&probe_batch.columns[lc], r) {
                    bad_null = true;
                    break;
                }
            }
            if bad_null {
                continue;
            }
        }
        out_hash[j] = hash_batch_key_cols(probe_batch, r, &spec.left_keys, seed);
        valid_mask |= 1u64 << j;
    }
    valid_mask
}

/// Vectorized 2-stage MLP `CHUNK = 64` probe for multi-key and general unchained tables
/// (`HashedRowIds` / `RowIds`), supporting `Inner`/`Left`/`Right`/`Full`/`Semi`/`Anti` with
/// exact per-key `null_eq` and `RowBlockStore` equality semantics.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn probe_batch_multikey_mlp(
    artifact: &JoinBuildArtifact,
    probe_batch: &VectorBatch<'_>,
    active_rows: Option<&[u32]>,
    active_len: usize,
    ut: &UnchainedTable,
    budget: Option<&Arc<dyn BudgetAccount>>,
    scratch: &mut ProbeScratch,
    out_batches: &mut VecDeque<OwnedBatch>,
) -> Result<(), EngineError> {
    let (spec, store, table) = (&artifact.spec, &artifact.store, &artifact.table);
    let (kind, seed, shift, dir) = (spec.kind, table.seed, ut.slot_shift, ut.dir.as_slice());
    let mark_build = matches!(kind, JoinKind::Right | JoinKind::Full);
    let all_keys_fast_valid = spec
        .left_keys
        .iter()
        .enumerate()
        .all(|(ki, &lc)| spec.key_null_eq(ki) || probe_batch.columns[lc].is_fast_all_valid());

    scratch.out_l.clear();
    scratch.out_r.clear();
    scratch.out_r_opt.clear();

    let (mut chunk_row, mut chunk_hash, mut chunk_slot, mut chunk_tag, mut chunk_entry) = (
        [0u32; PROBE_CHUNK],
        [0u64; PROBE_CHUNK],
        [0usize; PROBE_CHUNK],
        [0u16; PROBE_CHUNK],
        [0u64; PROBE_CHUNK],
    );
    let (mut cand_idx, mut cand_start) = ([0u8; PROBE_CHUNK + 1], [0usize; PROBE_CHUNK + 1]);
    let mut all_1to1 = active_rows.is_none();
    let mut pos = 0usize;

    let hashed_opt = match &ut.payload {
        UnchainedPayload::HashedRowIds(v) => Some(v.as_slice()),
        _ => None,
    };
    let rids_opt = match &ut.payload {
        UnchainedPayload::RowIds(v) => Some(v.as_slice()),
        _ => None,
    };

    macro_rules! for_bucket_matches {
        ($prow:expr, $h32:expr, $s:expr, $e:expr, |$rid:ident| $body:block) => {
            if let Some(entries) = hashed_opt {
                for &(eh, $rid) in &entries[$s..$e] {
                    if eh == $h32
                        && store.eq_row_vs_batch_mapped(
                            $rid,
                            probe_batch,
                            $prow as usize,
                            &spec.right_keys,
                            &spec.left_keys,
                            &spec.null_eq,
                            false,
                        )
                    {
                        $body
                    }
                }
            } else if let Some(rids) = rids_opt {
                for &$rid in &rids[$s..$e] {
                    if store.eq_row_vs_batch_mapped(
                        $rid,
                        probe_batch,
                        $prow as usize,
                        &spec.right_keys,
                        &spec.left_keys,
                        &spec.null_eq,
                        false,
                    ) {
                        $body
                    }
                }
            }
        };
    }

    while pos < active_len {
        let clen = (active_len - pos).min(PROBE_CHUNK);
        match active_rows {
            None => {
                for (j, slot) in chunk_row.iter_mut().enumerate().take(clen) {
                    *slot = (pos + j) as u32;
                }
            }
            Some(sel) => {
                chunk_row[..clen].copy_from_slice(&sel[pos..pos + clen]);
            }
        }
        let valid_key_mask = hash_chunk_multikey(
            probe_batch,
            spec,
            seed,
            all_keys_fast_valid,
            &chunk_row,
            clen,
            &mut chunk_hash,
        );
        for j in 0..clen {
            if ((valid_key_mask >> j) & 1) == 0 {
                continue;
            }
            let h = chunk_hash[j];
            let slot = (h >> shift) as usize;
            chunk_slot[j] = slot;
            chunk_tag[j] = bloom_tag(h);
            if let Some(p) = dir.get(slot) {
                prefetch_read(p);
            }
            if let Some(p) = dir.get(slot + 1) {
                prefetch_read(p);
            }
        }

        let mut bloom_mask = 0u64;
        let mut n_cand = 0usize;
        for j in 0..clen {
            if ((valid_key_mask >> j) & 1) == 0 {
                continue;
            }
            let entry = dir[chunk_slot[j] + 1];
            chunk_entry[j] = entry;
            let hit = (!entry & u64::from(chunk_tag[j])) == 0;
            bloom_mask |= u64::from(hit) << j;
            cand_idx[n_cand] = j as u8;
            n_cand += usize::from(hit);
        }
        for &j_u8 in &cand_idx[..n_cand] {
            let j = j_u8 as usize;
            let s = (dir[chunk_slot[j]] >> 16) as usize;
            cand_start[j] = s;
            if let Some(entries) = hashed_opt {
                if let Some(p) = entries.get(s) {
                    prefetch_read(p);
                }
            } else if let Some(rids) = rids_opt
                && let Some(p) = rids.get(s)
            {
                prefetch_read(p);
            }
        }

        match kind {
            JoinKind::Inner | JoinKind::Right => {
                for &j_u8 in &cand_idx[..n_cand] {
                    let j = j_u8 as usize;
                    let (prow, h32, s, e) = (
                        chunk_row[j],
                        chunk_hash[j] as u32,
                        cand_start[j],
                        (chunk_entry[j] >> 16) as usize,
                    );
                    for_bucket_matches!(prow, h32, s, e, |rid| {
                        if mark_build {
                            table.mark_matched(rid);
                        }
                        scratch.out_l.push(prow);
                        scratch.out_r.push(rid);
                        if scratch.out_l.len() >= BATCH_SIZE {
                            flush_non_null_chunks(
                                probe_batch,
                                false,
                                store,
                                budget,
                                &mut scratch.out_l,
                                &mut scratch.out_r,
                                out_batches,
                            )?;
                        }
                    });
                }
            }
            JoinKind::Semi | JoinKind::Anti => {
                let mut hit_mask = 0u64;
                for &j_u8 in &cand_idx[..n_cand] {
                    let j = j_u8 as usize;
                    let (prow, h32, s, e) = (
                        chunk_row[j],
                        chunk_hash[j] as u32,
                        cand_start[j],
                        (chunk_entry[j] >> 16) as usize,
                    );
                    let mut found = false;
                    for_bucket_matches!(prow, h32, s, e, |_rid| {
                        found = true;
                        break;
                    });
                    if found {
                        hit_mask |= 1u64 << j;
                    }
                }
                let full_mask = if clen == 64 {
                    u64::MAX
                } else {
                    (1u64 << clen) - 1
                };
                let mut emit_mask = if kind == JoinKind::Semi {
                    hit_mask
                } else {
                    !hit_mask
                } & full_mask;
                while emit_mask != 0 {
                    let j = emit_mask.trailing_zeros() as usize;
                    scratch.out_l.push(chunk_row[j]);
                    emit_mask &= emit_mask - 1;
                }
            }
            JoinKind::Left | JoinKind::Full => {
                for j in 0..clen {
                    let (prow, mut matched) = (chunk_row[j], 0usize);
                    if ((bloom_mask >> j) & 1) != 0 {
                        let (h32, s, e) = (
                            chunk_hash[j] as u32,
                            cand_start[j],
                            (chunk_entry[j] >> 16) as usize,
                        );
                        for_bucket_matches!(prow, h32, s, e, |rid| {
                            matched += 1;
                            all_1to1 &= matched == 1;
                            if mark_build {
                                table.mark_matched(rid);
                            }
                            scratch.out_l.push(prow);
                            scratch.out_r_opt.push(Some(rid));
                            if scratch.out_l.len() >= BATCH_SIZE {
                                let ident = all_1to1
                                    && pos + j + 1 == active_len
                                    && scratch.out_l.len() == probe_batch.raw_len;
                                flush_opt_chunks(
                                    probe_batch,
                                    ident,
                                    store,
                                    budget,
                                    &mut scratch.out_l,
                                    &mut scratch.out_r_opt,
                                    out_batches,
                                )?;
                                all_1to1 = false;
                            }
                        });
                    }
                    if matched == 0 {
                        scratch.out_l.push(prow);
                        scratch.out_r_opt.push(None);
                        if scratch.out_l.len() >= BATCH_SIZE {
                            flush_opt_chunks(
                                probe_batch,
                                false,
                                store,
                                budget,
                                &mut scratch.out_l,
                                &mut scratch.out_r_opt,
                                out_batches,
                            )?;
                            all_1to1 = false;
                        }
                    }
                }
            }
            _ => unreachable!(),
        }
        pos += clen;
    }

    match kind {
        JoinKind::Inner | JoinKind::Right => flush_non_null_chunks(
            probe_batch,
            false,
            store,
            budget,
            &mut scratch.out_l,
            &mut scratch.out_r,
            out_batches,
        ),
        JoinKind::Semi | JoinKind::Anti => {
            flush_semi_anti_rows(probe_batch, active_rows, &mut scratch.out_l, out_batches);
            Ok(())
        }
        JoinKind::Left | JoinKind::Full => flush_opt_chunks(
            probe_batch,
            all_1to1 && scratch.out_l.len() == probe_batch.raw_len,
            store,
            budget,
            &mut scratch.out_l,
            &mut scratch.out_r_opt,
            out_batches,
        ),
        _ => unreachable!(),
    }
}

/// Evaluates `spec.residual` on combined `[left_cols..., right_cols...]`, returning 3VL results.
pub(crate) fn eval_residual_3vl(
    combined: &OwnedBatch,
    spec: &JoinSpec,
) -> Result<Vec<Option<bool>>, EngineError> {
    let Some((arena, expr_id)) = &spec.residual else {
        return Ok(vec![Some(true); combined.len()]);
    };
    let res_col = eval_expr_arena(combined, arena, *expr_id, spec.dialect)?;
    Ok((0..combined.len())
        .map(|i| {
            (!col_row_is_null(&res_col, i)).then(|| extract_col_bool(&res_col, i).unwrap_or(false))
        })
        .collect())
}

/// Filters `cand_rids` in place using `spec.residual`, returning `true` if any discarded
/// candidate evaluated to `NULL` (3VL unknown).
pub(crate) fn filter_residual_candidates(
    probe_batch: &VectorBatch<'_>,
    phys: usize,
    store: &RowBlockStore,
    cand_rids: &mut Vec<RowId>,
    spec: &JoinSpec,
    budget: Option<&Arc<dyn BudgetAccount>>,
) -> Result<bool, EngineError> {
    if !spec.has_residual() || cand_rids.is_empty() {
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

#[inline]
fn emit_left_chunks(
    probe_batch: &VectorBatch<'_>,
    rows: &[u32],
    null_right_schema: Option<&[LogicalType]>,
    out_batches: &mut VecDeque<OwnedBatch>,
) {
    for chunk in rows.chunks(BATCH_SIZE) {
        let mut b = gather_to_owned_batch(probe_batch, chunk);
        if let Some(rs) = null_right_schema {
            append_null_cols(&mut b, rs);
        }
        out_batches.push_back(b);
    }
}

#[inline]
fn emit_mark_chunks(
    probe_batch: &VectorBatch<'_>,
    left_idx: &[u32],
    marks: &[Option<bool>],
    out_batches: &mut VecDeque<OwnedBatch>,
) {
    for (idx_chunk, m_chunk) in left_idx.chunks(BATCH_SIZE).zip(marks.chunks(BATCH_SIZE)) {
        let mut out = gather_to_owned_batch(probe_batch, idx_chunk);
        out.columns.push(build_mark_column(m_chunk));
        out_batches.push_back(out);
    }
}

#[allow(clippy::too_many_arguments)]
fn probe_batch_with_residual(
    artifact: &JoinBuildArtifact,
    probe_batch: &VectorBatch<'_>,
    active_rows: Option<&[u32]>,
    active_len: usize,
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
                let mut comb =
                    materialize_join_chunk(probe_batch, &pair_l, store, &pair_r, 0, budget)?;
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
            let kept: Vec<u32> = row_matched
                .iter()
                .enumerate()
                .filter(|&(_, &m)| (kind == JoinKind::Semi) == m)
                .map(|(i, _)| active_rows.map_or(i as u32, |s| s[i]))
                .collect();
            emit_left_chunks(probe_batch, &kept, None, out_batches);
        }
        JoinKind::Mark => {
            let (mut left_idx, mut marks) = (
                Vec::with_capacity(active_len),
                Vec::with_capacity(active_len),
            );
            for i in 0..active_len {
                let phys = active_rows.map_or(i, |s| s[i] as usize);
                left_idx.push(phys as u32);
                marks.push(if row_matched[i] {
                    Some(true)
                } else if row_res_null[i]
                    || table.probe_mark_has_null_match(store, probe_batch, phys, spec, budget)?
                {
                    None
                } else {
                    Some(false)
                });
            }
            emit_mark_chunks(probe_batch, &left_idx, &marks, out_batches);
        }
        _ if preserve_left => {
            let unm: Vec<u32> = row_matched
                .iter()
                .enumerate()
                .filter(|&(_, &m)| !m)
                .map(|(i, _)| active_rows.map_or(i as u32, |s| s[i]))
                .collect();
            emit_left_chunks(probe_batch, &unm, Some(&artifact.build_schema), out_batches);
        }
        _ => {}
    }
    Ok(())
}

/// Probes `probe_batch` against `artifact` and immediately drains all emitted chunks into `sink`.
#[allow(clippy::too_many_arguments)]
pub(super) fn probe_and_drain_to_sink(
    artifact: &JoinBuildArtifact,
    probe_batch: &VectorBatch<'_>,
    df_gate: &mut SelectivityGate,
    seq_counter: &mut u64,
    budget: Option<&Arc<dyn BudgetAccount>>,
    out_q: &mut VecDeque<OwnedBatch>,
    sink: &mut dyn BatchSink,
) -> Result<(), EngineError> {
    probe_batch_into_chunks(artifact, probe_batch, df_gate, seq_counter, budget, out_q)?;
    while let Some(ob) = out_q.pop_front() {
        sink.push_batch(ob)?;
    }
    Ok(())
}

/// Probes `probe_batch` against `artifact`, pushing resulting [`OwnedBatch`] chunks (`<= BATCH_SIZE`)
/// into `out_batches` with sequential `batch_seq` for direct non-pipeline callers.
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
    let start_len = out_batches.len();
    let mut sub_seq = 0u32;
    probe_batch_into_chunks_with_scratch(
        artifact,
        probe_batch,
        df_gate,
        &mut sub_seq,
        budget,
        &mut scratch,
        out_batches,
    )?;
    for b in out_batches.range_mut(start_len..) {
        b.batch_seq = *seq_counter;
        b.batch_sub_seq = 0;
        *seq_counter += 1;
    }
    Ok(())
}

/// Probes `probe_batch` against `artifact`, preserving `probe_batch.batch_seq` and assigning
/// monotonic per-input `batch_sub_seq` values on emitted chunks.
#[allow(clippy::too_many_arguments)]
fn probe_batch_into_chunks_with_scratch(
    artifact: &JoinBuildArtifact,
    probe_batch: &VectorBatch<'_>,
    df_gate: &mut SelectivityGate,
    sub_seq: &mut u32,
    budget: Option<&Arc<dyn BudgetAccount>>,
    scratch: &mut ProbeScratch,
    out_batches: &mut VecDeque<OwnedBatch>,
) -> Result<(), EngineError> {
    let start_len = out_batches.len();
    probe_batch_into_chunks_inner(artifact, probe_batch, df_gate, budget, scratch, out_batches)?;
    let seq = probe_batch.batch_seq;
    for b in out_batches.range_mut(start_len..) {
        b.batch_seq = seq;
        b.batch_sub_seq = *sub_seq;
        *sub_seq = sub_seq.saturating_add(1);
    }
    Ok(())
}

fn probe_batch_into_chunks_inner(
    artifact: &JoinBuildArtifact,
    probe_batch: &VectorBatch<'_>,
    df_gate: &mut SelectivityGate,
    budget: Option<&Arc<dyn BudgetAccount>>,
    scratch: &mut ProbeScratch,
    out_batches: &mut VecDeque<OwnedBatch>,
) -> Result<(), EngineError> {
    let n = probe_batch.len();
    if n == 0 {
        return Ok(());
    }
    let (spec, sel) = (&artifact.spec, probe_batch.sel.as_deref());
    let kind = spec.kind;

    // Semi-join fast path: exact Tier 0/1 DynamicFilter skips probe HT completely when types match.
    if kind == JoinKind::Semi
        && !spec.has_residual()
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
                out_batches.push_back(gather_to_owned_batch(probe_batch, chunk));
            }
            return Ok(());
        }
    }

    let use_amq = matches!(kind, JoinKind::Inner | JoinKind::Semi)
        && !spec.key_null_eq(0)
        && artifact.dynamic_filter.as_ref().is_some_and(|df| {
            df.is_always_false() || (!artifact.df_pushed_to_scan && df_gate.is_active())
        });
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
    let mut amq_sel_taken = use_amq.then(|| core::mem::take(&mut scratch.amq_sel));
    let res = probe_batch_after_amq(
        artifact,
        probe_batch,
        amq_sel_taken.as_deref().or(sel),
        budget,
        scratch,
        out_batches,
    );
    if let Some(buf) = amq_sel_taken.take() {
        scratch.amq_sel = buf;
    }
    res
}

fn probe_batch_after_amq(
    artifact: &JoinBuildArtifact,
    probe_batch: &VectorBatch<'_>,
    active_rows: Option<&[u32]>,
    budget: Option<&Arc<dyn BudgetAccount>>,
    scratch: &mut ProbeScratch,
    out_batches: &mut VecDeque<OwnedBatch>,
) -> Result<(), EngineError> {
    let (spec, store, table) = (&artifact.spec, &artifact.store, &artifact.table);
    let kind = spec.kind;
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
            return Ok(());
        }
        Some(delim_sel_buf.as_slice())
    } else {
        active_rows
    };

    let active_len = active_rows.map_or(probe_batch.raw_len, <[u32]>::len);
    if spec.has_residual() {
        return probe_batch_with_residual(
            artifact,
            probe_batch,
            active_rows,
            active_len,
            budget,
            out_batches,
        );
    }

    // Hoisted vectorized MLP fast paths for standard join kinds without `LeftDelim` or residual.
    if artifact.left_delim.is_none()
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
        if spec.left_keys.len() == 1 {
            let key_col = &probe_batch.columns[spec.left_keys[0]];
            if key_col.is_fast_all_valid() {
                let slice_opt = match (&key_col.logical_type, &key_col.data) {
                    (LogicalType::Int64, ColumnData::FlatI64(ks)) if !table.build_key_is_date32 => {
                        Some(IntKeySlice::I64(ks))
                    }
                    (LogicalType::Int32, ColumnData::FlatI32(ks)) if !table.build_key_is_date32 => {
                        Some(IntKeySlice::I32(ks))
                    }
                    (LogicalType::Date32, ColumnData::FlatI32(ks)) if table.build_key_is_date32 => {
                        Some(IntKeySlice::I32(ks))
                    }
                    _ => None,
                };
                if let Some(ks) = slice_opt
                    && probe_batch_i64_fast(
                        artifact,
                        probe_batch,
                        ks,
                        active_rows,
                        active_len,
                        budget,
                        scratch,
                        out_batches,
                    )?
                {
                    return Ok(());
                }
            }
            // Vectorized `StringView` MLP probe for single-key `Utf8` / `Binary` joins.
            if !spec.key_null_eq(0)
                && let PrimaryIndex::Unchained(ut) = &table.primary
                && let UnchainedPayload::InlineStr(entries) = &ut.payload
                && matches!(
                    (table.build_key_is_binary, &key_col.logical_type),
                    (false, LogicalType::Utf8) | (true, LogicalType::Binary)
                )
                && let ColumnData::StringView { views, buffers } = &key_col.data
            {
                probe_batch_str_mlp(
                    artifact,
                    probe_batch,
                    key_col,
                    views,
                    buffers.as_slice(),
                    active_rows,
                    active_len,
                    ut,
                    entries,
                    budget,
                    scratch,
                    out_batches,
                )?;
                return Ok(());
            }
        }
        // Vectorized 2-stage MLP probe for multi-key and general `HashedRowIds` / `RowIds` tables.
        if let PrimaryIndex::Unchained(ut) = &table.primary
            && matches!(
                ut.payload,
                UnchainedPayload::HashedRowIds(_) | UnchainedPayload::RowIds(_)
            )
        {
            probe_batch_multikey_mlp(
                artifact,
                probe_batch,
                active_rows,
                active_len,
                ut,
                budget,
                scratch,
                out_batches,
            )?;
            return Ok(());
        }
    }

    let mut cand_rids: Vec<RowId> = Vec::with_capacity(8);

    match kind {
        JoinKind::Semi | JoinKind::Anti => {
            let mut kept = Vec::with_capacity(active_len);
            for i in 0..active_len {
                let phys = active_rows.map_or(i, |s| s[i] as usize);
                table.probe_row_matches(store, probe_batch, phys, spec, &mut cand_rids);
                if (kind == JoinKind::Semi) != cand_rids.is_empty() {
                    kept.push(phys as u32);
                }
            }
            emit_left_chunks(probe_batch, &kept, None, out_batches);
            return Ok(());
        }
        JoinKind::Mark => {
            let (mut left_idx, mut marks) = (
                Vec::with_capacity(active_len),
                Vec::with_capacity(active_len),
            );
            for i in 0..active_len {
                let phys = active_rows.map_or(i, |s| s[i] as usize);
                left_idx.push(phys as u32);
                table.probe_row_matches(store, probe_batch, phys, spec, &mut cand_rids);
                marks.push(if !cand_rids.is_empty() {
                    Some(true)
                } else if table.probe_mark_has_null_match(store, probe_batch, phys, spec, budget)? {
                    None
                } else {
                    Some(false)
                });
            }
            emit_mark_chunks(probe_batch, &left_idx, &marks, out_batches);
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
                let b = if table.has_inline_payload() {
                    attach_right_cols(
                        probe_batch,
                        &out_l,
                        false,
                        table.gather_inline_optional_cols(&out_r),
                        0,
                    )
                } else {
                    materialize_join_chunk(probe_batch, &out_l, store, &out_r, 0, budget)?
                };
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
    let mut out = VectorBatch::dense(
        Vec::with_capacity(left_schema.len() + right_store.schema().len()),
        n,
        batch_seq,
    );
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

/// [`PipelineSink`] building a [`JoinBuildArtifact`] (backed by `RowBlockStore` +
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
    track_i64_key_col: Option<usize>,
    stats: BuildKeyStats,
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
            self.stats.record_batch(&batch, self.track_i64_key_col);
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
        schema: &[LogicalType],
        ctx: &SinkContext<'_>,
    ) -> Result<Box<dyn WorkerSink>, EngineError> {
        Ok(Box::new(BuildWorker {
            batches: Vec::new(),
            res: ctx.budget.register_pinned_reservation(),
            track_i64_key_col: track_i64_key_col(&self.spec, schema),
            stats: BuildKeyStats::empty(),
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
        let mut all_batches = Vec::new();
        let mut merged_stats = BuildKeyStats::empty();
        let mut has_i64_stats = false;
        for w in workers {
            if let Ok(bw) = w.into_any().downcast::<BuildWorker>() {
                has_i64_stats |= bw.track_i64_key_col.is_some();
                merged_stats.merge(bw.stats);
                all_batches.extend(bw.batches);
                drop(bw.res);
            }
        }
        all_batches.sort_by_key(VectorBatch::seq);
        let refs: Vec<&VectorBatch<'_>> = all_batches.iter().collect();
        let allow_df = allows_dynamic_filter(&self.spec);
        let want_df =
            allow_df && (self.spec.dynamic_filter.enabled || self.dyn_filter_slot.is_some());
        let (art, df_arc) = JoinBuildArtifact::build_from_batch_refs(
            &refs,
            flat_schema,
            &self.spec,
            ctx.hash_seed,
            want_df,
            has_i64_stats.then_some(&merged_stats),
            ctx.budget.register_pinned_reservation(),
            Some(exec),
            Some(cancel),
            allow_df && self.dyn_filter_slot.is_some(),
        )?;
        drop(all_batches);
        if allow_df && let (Some(slot), Some(df)) = (&self.dyn_filter_slot, &df_arc) {
            slot.publish_filters(vec![Arc::clone(df)]);
        }
        Ok(Some(StageArtifact::Custom(Arc::new(art))))
    }
}

/// Push-based probe [`PushOperator`] streaming probe batches against a finalized
/// [`JoinBuildArtifact`].
pub struct HashJoinProbeOp {
    artifact: Arc<JoinBuildArtifact>,
    gate: SelectivityGate,
    scratch: ProbeScratch,
    queued: VecDeque<OwnedBatch>,
    last_seq: Option<u64>,
    next_sub_seq: u32,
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
            last_seq: None,
            next_sub_seq: 0,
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

    fn probe_input(&mut self, batch: &VectorBatch<'_>) -> Result<(), EngineError> {
        let mut sub_seq = if self.last_seq == Some(batch.batch_seq) {
            batch.batch_sub_seq.max(self.next_sub_seq)
        } else {
            self.last_seq = Some(batch.batch_seq);
            batch.batch_sub_seq
        };
        probe_batch_into_chunks_with_scratch(
            &self.artifact,
            batch,
            &mut self.gate,
            &mut sub_seq,
            self.budget.as_ref(),
            &mut self.scratch,
            &mut self.queued,
        )?;
        self.next_sub_seq = sub_seq;
        Ok(())
    }
    fn pop_status(&mut self, output: &mut Option<OwnedBatch>) -> OpStatus {
        *output = self.queued.pop_front();
        if self.queued.is_empty() {
            OpStatus::NeedMoreInput
        } else {
            OpStatus::HaveMoreOutput
        }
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
        if let Err(e) = self.probe_input(batch) {
            return Some(Err(e));
        }
        Some(Ok(self.pop_status(output)))
    }

    fn execute(
        &mut self,
        input: Option<OwnedBatch>,
        output: &mut Option<OwnedBatch>,
    ) -> Result<OpStatus, EngineError> {
        if let Some(batch) = input {
            self.probe_input(&batch)?;
        }
        Ok(self.pop_status(output))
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
    ) -> Result<bool, crate::model::SourceError> {
        if cancel.is_cancelled() {
            return Err(crate::model::SourceError::new(
                "hash_join",
                crate::model::SourceErrorKind::Cancelled,
                "join cancelled",
            ));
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
        )
        .map_err(|e| {
            crate::model::SourceError::new(
                "hash_join",
                match e {
                    EngineError::OutOfMemory => crate::model::SourceErrorKind::OutOfMemory,
                    EngineError::Cancelled => crate::model::SourceErrorKind::Cancelled,
                    EngineError::Io(io) => crate::model::SourceErrorKind::Io(io),
                    _ => crate::model::SourceErrorKind::Corrupt,
                },
                alloc::format!("{e}"),
            )
        })?;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::super::hash_join_batches;
    use super::*;
    use crate::engine::BudgetPool;
    use crate::host::{InlineExecutor, NeverCancel};
    use crate::model::columnar::{BufferBacking, BufferBackingList, ScalarValue, StringView};

    fn make_str_col(ty: LogicalType, vals: &[Option<&[u8]>]) -> ColumnVector<'static> {
        let mut arena = Vec::new();
        let mut views = Vec::with_capacity(vals.len());
        let mut bm = ValidityBitmap::all_valid(vals.len());
        let mut any_null = false;
        for (i, opt) in vals.iter().enumerate() {
            match opt {
                Some(b) => {
                    if let Some(sv) = StringView::try_new_inline(b) {
                        views.push(sv);
                    } else {
                        let off = arena.len() as u32;
                        arena.extend_from_slice(b);
                        views.push(StringView::new_outline(b, 0, off));
                    }
                }
                None => {
                    views.push(StringView::EMPTY);
                    bm.set_null(i);
                    any_null = true;
                }
            }
        }
        let buffers = if arena.is_empty() {
            BufferBackingList::Empty
        } else {
            BufferBackingList::One(BufferBacking::from_vec(arena))
        };
        ColumnVector::with_validity(
            ty,
            ColumnData::StringView { views, buffers },
            any_null.then_some(bm),
        )
    }

    #[test]
    fn i32_and_i64_share_mlp_probe_across_all_join_kinds() {
        // Sparse i64 build keys force UnchainedTable (not PerfectArray).
        let build_schema = vec![LogicalType::Int64, LogicalType::Float64];
        let build_batch = VectorBatch::dense(
            vec![
                ColumnVector::new(
                    LogicalType::Int64,
                    ColumnData::FlatI64(vec![10, 5_000_000, 5_000_000, 9_000_000]),
                ),
                ColumnVector::new(
                    LogicalType::Float64,
                    ColumnData::FlatF64(vec![1.0, 2.0, 3.0, 4.0]),
                ),
            ],
            4,
            0,
        );
        // Probe with FlatI32 keys (widened in chunk loader to share i64 MLP core).
        let probe_schema = vec![LogicalType::Int32, LogicalType::Int64];
        let probe_batch = VectorBatch::dense(
            vec![
                ColumnVector::new(
                    LogicalType::Int32,
                    ColumnData::FlatI32(vec![10, 20, 5_000_000]),
                ),
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![100, 200, 300])),
            ],
            3,
            0,
        );
        let budget = BudgetPool::new(usize::MAX, None);
        let expected_counts = [
            (JoinKind::Inner, 3usize),
            (JoinKind::Left, 4),
            (JoinKind::Right, 4),
            (JoinKind::Full, 5),
            (JoinKind::Semi, 2),
            (JoinKind::Anti, 1),
        ];
        for (kind, exp) in expected_counts {
            let spec = JoinSpec::new(kind, vec![0], vec![0]);
            let (out, _) = hash_join_batches(
                core::slice::from_ref(&probe_batch),
                &probe_schema,
                core::slice::from_ref(&build_batch),
                &build_schema,
                &spec,
                &budget,
                42,
                &InlineExecutor,
                &NeverCancel,
            )
            .unwrap();
            let total: usize = out.iter().map(VectorBatch::len).sum();
            assert_eq!(total, exp, "failed for {kind:?}");
        }
    }

    #[test]
    fn string_view_mlp_probe_inline_outline_nulls_and_binary_guard() {
        let long_a = b"outline_string_key_exceeding_12_bytes_alpha";
        let long_b = b"outline_string_key_exceeding_12_bytes_bravo";
        let long_miss = b"outline_string_key_exceeding_12_bytes_miss!";

        let build_schema = vec![LogicalType::Utf8, LogicalType::Int64];
        let build_batch = VectorBatch::dense(
            vec![
                make_str_col(
                    LogicalType::Utf8,
                    &[Some(b"k1"), Some(long_a), Some(long_a), None, Some(long_b)],
                ),
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![1, 2, 3, 4, 5])),
            ],
            5,
            0,
        );
        let probe_schema = vec![LogicalType::Utf8, LogicalType::Int64];
        let probe_batch = VectorBatch::dense(
            vec![
                make_str_col(
                    LogicalType::Utf8,
                    &[Some(b"k1"), Some(long_a), Some(long_miss), None],
                ),
                ColumnVector::new(
                    LogicalType::Int64,
                    ColumnData::FlatI64(vec![10, 20, 30, 40]),
                ),
            ],
            4,
            0,
        );

        let budget = BudgetPool::new(usize::MAX, None);
        // Matches: "k1" -> 1 row, long_a -> 2 rows; unmatched probe: long_miss, None (2 rows);
        // unmatched build: None, long_b (2 rows).
        let expected_counts = [
            (JoinKind::Inner, 3usize),
            (JoinKind::Left, 5),
            (JoinKind::Right, 5),
            (JoinKind::Full, 7),
            (JoinKind::Semi, 2),
            (JoinKind::Anti, 2),
        ];
        for (kind, exp) in expected_counts {
            let spec = JoinSpec::new(kind, vec![0], vec![0]);
            let (out, _) = hash_join_batches(
                core::slice::from_ref(&probe_batch),
                &probe_schema,
                core::slice::from_ref(&build_batch),
                &build_schema,
                &spec,
                &budget,
                99,
                &InlineExecutor,
                &NeverCancel,
            )
            .unwrap();
            let total: usize = out.iter().map(VectorBatch::len).sum();
            assert_eq!(total, exp, "string MLP failed for {kind:?}");
        }

        // Binary probe vs Utf8 build must NOT match.
        let bin_probe_schema = vec![LogicalType::Binary];
        let bin_probe = VectorBatch::dense(
            vec![make_str_col(
                LogicalType::Binary,
                &[Some(b"k1"), Some(long_a)],
            )],
            2,
            0,
        );
        let (bin_out, _) = hash_join_batches(
            core::slice::from_ref(&bin_probe),
            &bin_probe_schema,
            core::slice::from_ref(&build_batch),
            &build_schema,
            &JoinSpec::new(JoinKind::Inner, vec![0], vec![0]),
            &budget,
            99,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        assert_eq!(bin_out.iter().map(VectorBatch::len).sum::<usize>(), 0);
    }

    #[test]
    fn multikey_mlp_probe_and_null_eq_semantics() {
        let schema = vec![LogicalType::Utf8, LogicalType::Int64, LogicalType::Int64];
        let build = VectorBatch::dense(
            vec![
                make_str_col(
                    LogicalType::Utf8,
                    &[Some(b"a"), Some(b"a"), Some(b"b"), None],
                ),
                ColumnVector::with_validity(
                    LogicalType::Int64,
                    ColumnData::FlatI64(vec![1, 2, 0, 7]),
                    Some({
                        let mut bm = ValidityBitmap::all_valid(4);
                        bm.set_null(2);
                        bm
                    }),
                ),
                ColumnVector::new(
                    LogicalType::Int64,
                    ColumnData::FlatI64(vec![10, 20, 30, 40]),
                ),
            ],
            4,
            0,
        );
        let probe = VectorBatch::dense(
            vec![
                make_str_col(
                    LogicalType::Utf8,
                    &[Some(b"a"), Some(b"b"), None, Some(b"z")],
                ),
                ColumnVector::with_validity(
                    LogicalType::Int64,
                    ColumnData::FlatI64(vec![1, 0, 7, 1]),
                    Some({
                        let mut bm = ValidityBitmap::all_valid(4);
                        bm.set_null(1);
                        bm
                    }),
                ),
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![1, 2, 3, 4])),
            ],
            4,
            0,
        );
        let budget = BudgetPool::new(usize::MAX, None);

        // Standard SQL NULL != NULL: only ("a", 1) matches.
        let (out1, _) = hash_join_batches(
            core::slice::from_ref(&probe),
            &schema,
            core::slice::from_ref(&build),
            &schema,
            &JoinSpec::new(JoinKind::Inner, vec![0, 1], vec![0, 1]),
            &budget,
            7,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        assert_eq!(out1.iter().map(VectorBatch::len).sum::<usize>(), 1);
        assert_eq!(
            out1[0].columns[5].slice_row_scalar(0),
            ScalarValue::Int64(10)
        );

        // Mixed null_eq = [false, true]: ("a", 1) AND ("b", NULL) match; (NULL, 7) does NOT match.
        let (out2, _) = hash_join_batches(
            core::slice::from_ref(&probe),
            &schema,
            core::slice::from_ref(&build),
            &schema,
            &JoinSpec::new(JoinKind::Inner, vec![0, 1], vec![0, 1]).with_null_eq(vec![false, true]),
            &budget,
            7,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        assert_eq!(out2.iter().map(VectorBatch::len).sum::<usize>(), 2);
    }

    #[cfg(feature = "std")]
    #[test]
    fn parallel_64_shard_string_and_multikey_build_and_cancel() {
        struct AlwaysCancel;
        impl CancelToken for AlwaysCancel {
            fn is_cancelled(&self) -> bool {
                true
            }
        }

        let n = if cfg!(miri) { 64usize } else { 18_000usize };
        let build_schema = vec![LogicalType::Utf8, LogicalType::Int64];
        let mut build_batches = Vec::new();
        for start in (0..n).step_by(BATCH_SIZE) {
            let len = (n - start).min(BATCH_SIZE);
            let mut arena = Vec::new();
            let mut views = Vec::with_capacity(len);
            let mut ids = Vec::with_capacity(len);
            for i in start..start + len {
                let s = if (i & 1) == 0 {
                    alloc::format!("k{i}")
                } else {
                    alloc::format!("long_parallel_key_{i:08}")
                };
                if let Some(sv) = StringView::try_new_inline(s.as_bytes()) {
                    views.push(sv);
                } else {
                    let off = arena.len() as u32;
                    arena.extend_from_slice(s.as_bytes());
                    views.push(StringView::new_outline(s.as_bytes(), 0, off));
                }
                ids.push(i as i64);
            }
            let buffers = if arena.is_empty() {
                BufferBackingList::Empty
            } else {
                BufferBackingList::One(BufferBacking::from_vec(arena))
            };
            build_batches.push(VectorBatch::dense(
                vec![
                    ColumnVector::new(LogicalType::Utf8, ColumnData::StringView { views, buffers }),
                    ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(ids)),
                ],
                len,
                (start / BATCH_SIZE) as u64,
            ));
        }

        let probe_batch = build_batches[0].clone();
        let exec = crate::host::ThreadPoolExecutor::new(4);
        let budget = BudgetPool::new(usize::MAX, None);

        // 1. Parallel 64-shard single-key StringView build + MLP probe.
        let (out_str, _) = hash_join_batches(
            core::slice::from_ref(&probe_batch),
            &build_schema,
            &build_batches,
            &build_schema,
            &JoinSpec::new(JoinKind::Inner, vec![0], vec![0]),
            &budget,
            123,
            &exec,
            &NeverCancel,
        )
        .unwrap();
        assert_eq!(
            out_str.iter().map(VectorBatch::len).sum::<usize>(),
            probe_batch.len()
        );

        // 2. Parallel 64-shard multi-key (Utf8, Int64) build + MLP probe.
        let (out_mk, _) = hash_join_batches(
            core::slice::from_ref(&probe_batch),
            &build_schema,
            &build_batches,
            &build_schema,
            &JoinSpec::new(JoinKind::Inner, vec![0, 1], vec![0, 1]),
            &budget,
            456,
            &exec,
            &NeverCancel,
        )
        .unwrap();
        assert_eq!(
            out_mk.iter().map(VectorBatch::len).sum::<usize>(),
            probe_batch.len()
        );

        // 3. CancelToken aborts cleanly.
        let cancelled = hash_join_batches(
            core::slice::from_ref(&probe_batch),
            &build_schema,
            &build_batches,
            &build_schema,
            &JoinSpec::new(JoinKind::Inner, vec![0], vec![0]),
            &budget,
            123,
            &exec,
            &AlwaysCancel,
        );
        assert!(matches!(cancelled, Err(EngineError::Cancelled)));
    }
}
