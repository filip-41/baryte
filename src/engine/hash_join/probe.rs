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
use super::super::filter::eval_expr_arena;
use super::super::pipeline::{
    BatchSink, OpStatus, PipelineSink, PushOperator, SinkContext, StageArtifact, WorkerSink,
};
use super::super::row_store::{RowBlockStore, RowId, RowLayout};
use super::super::sort::{col_row_is_null, gather_to_owned_batch_ex, push_default_slot};
use super::super::unwrap_dict_type;
use super::table::{
    BuildKeyStats, JoinHashTable, JoinTableKind, PerfectLayout, PrimaryIndex, UnchainedPayload,
    bloom_tag,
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
                refs, layout, st, spec, seed, want_df, exec,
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
            let (table, df_opt) = JoinHashTable::build_with_stats(
                &store,
                spec,
                seed,
                want_df,
                exec,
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
    out_r_pairs: Vec<(i64, RowId)>,
    out_pack8: Vec<(i64, u64)>,
    out_pack24: Vec<(i64, [u8; 24])>,
    out_nulls: Option<ValidityBitmap>,
}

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

/// Unified 2-stage MLP `CHUNK = 64` unchained probe across `(i64, RowId)` and self-contained
/// inline fixed-width `(i64, u64)` / `(i64, [u8; 24])` payloads (`Inner`/`Right`/`Left`/`Full`/
/// `Semi`/`Anti`), splitting hash+slot+tag calculation from `dir[slot + 1]` loads for MLP.
#[allow(clippy::too_many_arguments)]
fn probe_unchained_pairs_mlp<T: Copy, P: Copy>(
    probe_batch: &VectorBatch<'_>,
    keys: &[T],
    active_rows: Option<&[u32]>,
    active_len: usize,
    kind: JoinKind,
    seed: u64,
    shift: u32,
    dir: &[u64],
    entries: &[(i64, P)],
    zero_payload: P,
    to_i64: impl Fn(T) -> i64 + Copy,
    on_match: impl Fn(P) + Copy,
    out_l: &mut Vec<u32>,
    out_e: &mut Vec<(i64, P)>,
    out_nulls: &mut Option<ValidityBitmap>,
    out_batches: &mut VecDeque<OwnedBatch>,
    mut materialize_right: impl FnMut(
        &[(i64, P)],
        Option<&ValidityBitmap>,
    ) -> Result<Vec<ColumnVector<'static>>, EngineError>,
) -> Result<(), EngineError> {
    const CHUNK: usize = 64;
    out_l.clear();
    out_e.clear();
    *out_nulls = None;

    macro_rules! flush_entries {
        ($ident:expr) => {
            if !out_l.is_empty() {
                let bm = out_nulls.take();
                let right_cols = materialize_right(out_e, bm.as_ref())?;
                let b = attach_right_cols(probe_batch, out_l, $ident, right_cols, 0);
                out_batches.push_back(b);
                out_l.clear();
                out_e.clear();
            }
        };
    }

    let (mut chunk_row, mut chunk_key, mut chunk_slot, mut chunk_tag, mut chunk_entry) = (
        [0u32; CHUNK],
        [0i64; CHUNK],
        [0usize; CHUNK],
        [0u16; CHUNK],
        [0u64; CHUNK],
    );
    let (mut cand_row, mut cand_key, mut cand_slot, mut cand_start, mut cand_entry, mut cand_idx) = (
        [0u32; CHUNK + 1],
        [0i64; CHUNK + 1],
        [0usize; CHUNK + 1],
        [0usize; CHUNK + 1],
        [0u64; CHUNK + 1],
        [0u8; CHUNK + 1],
    );
    let mut all_1to1 = active_rows.is_none();
    let mut pos = 0usize;

    while pos < active_len {
        let clen = (active_len - pos).min(CHUNK);
        let mut fill_lane = |j: usize, row: u32, raw_k: T| {
            let pk = to_i64(raw_k);
            let h = hash_numeric_i64(pk, seed);
            let slot = (h >> shift) as usize;
            chunk_row[j] = row;
            chunk_key[j] = pk;
            chunk_slot[j] = slot;
            chunk_tag[j] = bloom_tag(h);
            if let Some(p) = dir.get(slot) {
                prefetch_read(p);
            }
            if let Some(p) = dir.get(slot + 1) {
                prefetch_read(p);
            }
        };
        match active_rows {
            None => {
                for (j, &raw_k) in keys[pos..pos + clen].iter().enumerate() {
                    fill_lane(j, (pos + j) as u32, raw_k);
                }
            }
            Some(sel) => {
                for (j, &r_u32) in sel[pos..pos + clen].iter().enumerate() {
                    fill_lane(j, r_u32, keys[r_u32 as usize]);
                }
            }
        }
        match kind {
            JoinKind::Inner | JoinKind::Right | JoinKind::Semi => {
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
                    if kind == JoinKind::Semi {
                        if entries[s..e].iter().any(|&(k, _)| k == pk) {
                            out_l.push(prow);
                        }
                    } else {
                        for &(k, p) in &entries[s..e] {
                            if k == pk {
                                on_match(p);
                                out_l.push(prow);
                                out_e.push((k, p));
                                if out_l.len() >= BATCH_SIZE {
                                    flush_entries!(false);
                                }
                            }
                        }
                    }
                }
            }
            JoinKind::Anti => {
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
                    if let Some(p) = entries.get(s) {
                        prefetch_read(p);
                    }
                }
                let mut hit_mask = 0u64;
                for c in 0..n_cand {
                    let j = cand_idx[c] as usize;
                    let (pk, s, e) = (chunk_key[j], cand_start[c], (chunk_entry[j] >> 16) as usize);
                    if entries[s..e].iter().any(|&(k, _)| k == pk) {
                        hit_mask |= 1u64 << j;
                    }
                }
                let valid_mask = if clen == 64 {
                    u64::MAX
                } else {
                    (1u64 << clen) - 1
                };
                let mut miss_mask = (!hit_mask) & valid_mask;
                while miss_mask != 0 {
                    let j = miss_mask.trailing_zeros() as usize;
                    out_l.push(chunk_row[j]);
                    miss_mask &= miss_mask - 1;
                }
            }
            JoinKind::Left | JoinKind::Full => {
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
                    if let Some(p) = entries.get(s) {
                        prefetch_read(p);
                    }
                }
                for j in 0..clen {
                    let (prow, mut matched) = (chunk_row[j], 0usize);
                    macro_rules! maybe_flush_left {
                        () => {
                            if out_l.len() >= BATCH_SIZE {
                                let ident = all_1to1
                                    && pos + j + 1 == active_len
                                    && out_l.len() == probe_batch.raw_len;
                                flush_entries!(ident);
                                all_1to1 = false;
                            }
                        };
                    }
                    if ((bloom_mask >> j) & 1) != 0 {
                        let (s, e, pk) =
                            (cand_start[j], (chunk_entry[j] >> 16) as usize, chunk_key[j]);
                        for &(k, p) in &entries[s..e] {
                            if k == pk {
                                matched += 1;
                                all_1to1 &= matched == 1;
                                on_match(p);
                                out_l.push(prow);
                                out_e.push((k, p));
                                if let Some(bm) = out_nulls.as_mut() {
                                    bm.push(true);
                                }
                                maybe_flush_left!();
                            }
                        }
                    }
                    if matched == 0 {
                        let row_pos = out_l.len();
                        out_l.push(prow);
                        out_e.push((0, zero_payload));
                        out_nulls
                            .get_or_insert_with(|| ValidityBitmap::all_valid(row_pos))
                            .push(false);
                        maybe_flush_left!();
                    }
                }
            }
            _ => unreachable!(),
        }
        pos += clen;
    }

    match kind {
        JoinKind::Semi | JoinKind::Anti => {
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
        JoinKind::Left | JoinKind::Full => {
            flush_entries!(all_1to1 && out_l.len() == probe_batch.raw_len);
        }
        _ => flush_entries!(false),
    }
    Ok(())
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
    budget: Option<&Arc<dyn BudgetAccount>>,
    scratch: &mut ProbeScratch,
    out_batches: &mut VecDeque<OwnedBatch>,
    to_i64: impl Fn(T) -> i64 + Copy,
) -> Result<bool, EngineError> {
    let (spec, store, table) = (&artifact.spec, &artifact.store, &artifact.table);
    let kind = spec.kind;
    let mark_build = matches!(kind, JoinKind::Right | JoinKind::Full);

    scratch.out_l.clear();
    scratch.out_r.clear();
    scratch.out_r_opt.clear();

    macro_rules! flush_non_null {
        ($ident:expr) => {
            flush_non_null_chunks(
                probe_batch,
                $ident,
                store,
                budget,
                &mut scratch.out_l,
                &mut scratch.out_r,
                out_batches,
            )?
        };
    }
    macro_rules! flush_opt {
        ($ident:expr) => {
            if !scratch.out_l.is_empty() {
                out_batches.push_back(materialize_join_chunk_opt(
                    probe_batch,
                    &scratch.out_l,
                    $ident,
                    store,
                    &scratch.out_r_opt,
                    0,
                    budget,
                )?);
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
                    let ident = active_rows.is_none() && scratch.out_l.len() == probe_batch.raw_len;
                    for chunk in scratch.out_l.chunks(BATCH_SIZE) {
                        out_batches.push_back(gather_to_owned_batch_ex(
                            probe_batch,
                            chunk,
                            ident && scratch.out_l.len() <= BATCH_SIZE,
                        ));
                    }
                    scratch.out_l.clear();
                }
                JoinKind::Inner | JoinKind::Right => {
                    macro_rules! push_ir {
                        ($r:expr, $rid:expr) => {{
                            if mark_build {
                                table.mark_matched($rid);
                            }
                            scratch.out_l.push($r as u32);
                            scratch.out_r.push($rid);
                        }};
                    }
                    match &perf.layout {
                        PerfectLayout::DenseFull { row_ids } => {
                            for_active!(r, k => {
                                let off = (k as u64).wrapping_sub(min_u);
                                if off < range_len {
                                    push_ir!(r, row_ids[off as usize]);
                                }
                            });
                            flush_non_null!(
                                active_rows.is_none() && scratch.out_l.len() == probe_batch.raw_len
                            );
                        }
                        PerfectLayout::UniqueSparse { present, row_ids } => {
                            for_active!(r, k => {
                                let off = (k as u64).wrapping_sub(min_u);
                                if off < range_len {
                                    let idx = off as usize;
                                    if (present[idx >> 6] & (1u64 << (idx & 63))) != 0 {
                                        push_ir!(r, row_ids[idx]);
                                    }
                                }
                            });
                            flush_non_null!(
                                active_rows.is_none() && scratch.out_l.len() == probe_batch.raw_len
                            );
                        }
                        PerfectLayout::Multi { offsets, row_ids } => {
                            for_active!(r, k => {
                                let off = (k as u64).wrapping_sub(min_u);
                                if off < range_len {
                                    let idx = off as usize;
                                    for &rid in
                                        &row_ids[offsets[idx] as usize..offsets[idx + 1] as usize]
                                    {
                                        push_ir!(r, rid);
                                        if scratch.out_l.len() >= BATCH_SIZE {
                                            flush_non_null!(false);
                                        }
                                    }
                                }
                            });
                            flush_non_null!(false);
                        }
                    }
                }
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
            let (seed, shift, dir) = (table.seed, ut.slot_shift, ut.dir.as_slice());
            macro_rules! run_mlp {
                ($entries:expr, $zero:expr, $on_match:expr, $out_e:expr, $mat:expr) => {{
                    probe_unchained_pairs_mlp(
                        probe_batch,
                        keys,
                        active_rows,
                        active_len,
                        kind,
                        seed,
                        shift,
                        dir,
                        $entries,
                        $zero,
                        to_i64,
                        $on_match,
                        &mut scratch.out_l,
                        $out_e,
                        &mut scratch.out_nulls,
                        out_batches,
                        $mat,
                    )?;
                    Ok(true)
                }};
            }
            let inline_kind = matches!(
                kind,
                JoinKind::Inner | JoinKind::Left | JoinKind::Semi | JoinKind::Anti
            );
            match &ut.payload {
                UnchainedPayload::InlinePack8 { entries, layout } if inline_kind => run_mlp!(
                    entries.as_slice(),
                    0u64,
                    |_| {},
                    &mut scratch.out_pack8,
                    |es, bm| Ok(layout.materialize_pack8(es, bm))
                ),
                UnchainedPayload::InlinePack24 { entries, layout } if inline_kind => run_mlp!(
                    entries.as_slice(),
                    [0u8; 24],
                    |_| {},
                    &mut scratch.out_pack24,
                    |es, bm| Ok(layout.materialize_pack24(es, bm))
                ),
                UnchainedPayload::InlineI64(pairs) => run_mlp!(
                    pairs.as_slice(),
                    RowId(0),
                    |rid| if mark_build {
                        table.mark_matched(rid)
                    },
                    &mut scratch.out_r_pairs,
                    |es, bm| {
                        if let Some(vbm) = bm {
                            scratch.out_r_opt.clear();
                            scratch.out_r_opt.extend(
                                es.iter()
                                    .enumerate()
                                    .map(|(i, &(_, rid))| vbm.is_valid(i).then_some(rid)),
                            );
                            Ok(store
                                .gather_optional_to_batch(&scratch.out_r_opt, 0, budget)?
                                .columns)
                        } else {
                            scratch.out_r.clear();
                            scratch.out_r.extend(es.iter().map(|&(_, rid)| rid));
                            Ok(store.gather_to_batch(&scratch.out_r, 0, budget)?.columns)
                        }
                    }
                ),
                _ => Ok(false),
            }
        }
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
            macro_rules! run_fast {
                ($keys:expr, $conv:expr) => {
                    probe_batch_i64_fast(
                        artifact,
                        probe_batch,
                        $keys,
                        active_rows,
                        active_len,
                        budget,
                        scratch,
                        out_batches,
                        $conv,
                    )?
                };
            }
            let handled = match (&key_col.logical_type, &key_col.data) {
                (LogicalType::Int64, ColumnData::FlatI64(ks)) if !table.build_key_is_date32 => {
                    run_fast!(ks, |x| x)
                }
                (LogicalType::Int32, ColumnData::FlatI32(ks)) if !table.build_key_is_date32 => {
                    run_fast!(ks, i64::from)
                }
                (LogicalType::Date32, ColumnData::FlatI32(ks)) if table.build_key_is_date32 => {
                    run_fast!(ks, i64::from)
                }
                _ => false,
            };
            if handled {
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
