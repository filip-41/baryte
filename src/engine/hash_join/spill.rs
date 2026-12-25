//! Grace `ProbeAndSpill` out-of-core hash join reusing shared [`RadixPartitionStore`] and
//! [`BudgetPool`] (`pinned_bytes` vs `spillable_bytes`) with `>= 80%` skew horizontal
//! chunk-sliced rounds.

use alloc::collections::VecDeque;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};

use crate::host::{CancelToken, Executor};
use crate::ir::{JoinKind, JoinSpec};
use crate::model::columnar::{
    BATCH_SIZE, BudgetAccount, LogicalType, OwnedBatch, SelectivityGate, VectorBatch,
};

use super::super::EngineError;
use super::super::budget::{BudgetPool, logical_type_row_width};
use super::super::eval_ops::hash_batch_key_cols;
use super::super::pipeline::{BatchSink, BatchSpool};
use super::super::radix_partition::{RadixBucket, RadixPartitionStore};
use super::super::row_store::{RowBlockStore, RowLayout};
use super::super::sort::col_row_is_null;
use super::super::unwrap_dict_type;
use super::probe::{
    JoinBuildArtifact, LeftDelimDedup, append_null_cols, build_mark_column, build_null_left_batch,
    collect_unmatched_build_batches, filter_residual_candidates, gather_to_owned_batch,
    materialize_join_chunk, probe_batch_into_chunks,
};
use super::table::JoinHashTable;

const SPILL_PARTITIONS: usize = 16;
const SPILL_PART_SHIFT: u32 = 60;
const SKEW_THRESHOLD_NUM: usize = 80;
const SKEW_THRESHOLD_DEN: usize = 100;

/// Diagnostic counters emitted by Grace `ProbeAndSpill` and in-memory hash join runs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct JoinStats {
    /// Total spilled bytes written to [`crate::host::SpillIo`].
    pub spilled_bytes: u64,
    /// Number of build partitions kept resident in Round 0 (`ProbeAndSpill`).
    pub resident_partitions: usize,
    /// Number of build partitions spilled to external storage.
    pub spilled_partitions: usize,
    /// Number of partitions handled via `>= 80%` skew horizontal chunk-sliced rounds.
    pub horizontal_skew_rounds: usize,
    /// Total horizontal build chunks processed across all skew rounds.
    pub horizontal_chunks: usize,
    /// Number of recursive radix sub-partition passes triggered on uniform oversized partitions.
    pub recursive_repartitions: usize,
}

#[inline]
fn estimate_build_artifact_bytes(rows: usize, build_row_width: usize) -> usize {
    if rows == 0 {
        return 0;
    }
    let slots = rows.next_power_of_two().max(64);
    rows.saturating_mul(build_row_width.max(8) + 24)
        .saturating_add((slots + 1).saturating_mul(8))
}

struct SpillCtx<'a> {
    left_schema: &'a [LogicalType],
    right_schema: &'a [LogicalType],
    right_row_w: usize,
    spec: &'a JoinSpec,
    global_build_has_null: bool,
    global_build_non_empty: bool,
    budget: &'a BudgetPool,
    budget_acct: Option<&'a Arc<dyn BudgetAccount>>,
    spilled_counter: &'a AtomicU64,
    exec: &'a dyn Executor,
    cancel: &'a dyn CancelToken,
}

struct HorizState {
    matched_bits: Vec<u64>,
    mark_null_bits: Vec<u64>,
    single_counts: Vec<u8>,
}

/// Executes a budgeted Grace `ProbeAndSpill` hash join over `left_batches` (probe) and
/// `right_batches` (build), streaming output batches directly into `sink`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_grace_probe_and_spill(
    left_batches: &[VectorBatch<'_>],
    left_schema: &[LogicalType],
    right_batches: &[VectorBatch<'_>],
    right_schema: &[LogicalType],
    spec: &JoinSpec,
    budget: &BudgetPool,
    seed: u64,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
    sink: &mut dyn BatchSink,
) -> Result<JoinStats, EngineError> {
    let mut stats = JoinStats::default();
    let spilled_counter = AtomicU64::new(0);
    let flat_left: Vec<LogicalType> = left_schema.iter().map(unwrap_dict_type).collect();
    let flat_right: Vec<LogicalType> = right_schema.iter().map(unwrap_dict_type).collect();
    let right_row_w = flat_right
        .iter()
        .map(logical_type_row_width)
        .fold(0usize, usize::saturating_add)
        .max(8);
    let budget_acct: Option<Arc<dyn BudgetAccount>> =
        (budget.limit() >= 4096).then(|| Arc::new(budget.clone()) as Arc<dyn BudgetAccount>);

    // Phase 1: Partition build side into 16 shared `RadixPartitionStore` buckets.
    let mut build_store = RadixPartitionStore::new(
        &flat_right,
        SPILL_PARTITIONS,
        budget.register_default_reservation(),
    );
    let mut build_null_rows_exist = false;
    for b in right_batches {
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        if spec.kind == JoinKind::Mark && !build_null_rows_exist {
            let sel = b.sel.as_deref();
            build_null_rows_exist = (0..b.len()).any(|i| {
                let phys = sel.map_or(i, |s| s[i] as usize);
                spec.right_keys
                    .iter()
                    .enumerate()
                    .any(|(ki, &rc)| !spec.key_null_eq(ki) && col_row_is_null(&b.columns[rc], phys))
            });
        }
        build_store.push_batch_by_keys(b, &spec.right_keys, seed, Some(&spilled_counter))?;
    }

    let round0_cap = ((budget.limit() * 45) / 100).max(32 * 1024);
    let mut is_spilled = [false; SPILL_PARTITIONS];
    let mut resident_rows_est = 0usize;
    let total_build_rows: usize = build_store
        .buckets()
        .iter()
        .map(RadixBucket::total_rows)
        .sum();
    let global_build_non_empty = total_build_rows > 0;
    if build_store.buckets().iter().any(RadixBucket::has_spilled)
        || estimate_build_artifact_bytes(total_build_rows, right_row_w) > round0_cap
    {
        for (p, bucket) in build_store.buckets().iter().enumerate() {
            if bucket.total_rows() == 0 {
                continue;
            }
            let cand = resident_rows_est.saturating_add(bucket.total_rows());
            if !bucket.has_spilled()
                && estimate_build_artifact_bytes(cand, right_row_w) <= round0_cap
            {
                resident_rows_est = cand;
            } else {
                is_spilled[p] = true;
            }
        }
        if is_spilled.iter().any(|&s| s) {
            build_store.flush_selected_to_spill(Some(&is_spilled), Some(&spilled_counter))?;
        }
    }

    let (mut build_buckets, build_stage_res) = build_store.into_parts();
    let mut resident_batches: Vec<OwnedBatch> = Vec::new();
    let mut spilled_build: Vec<Option<RadixBucket>> = (0..SPILL_PARTITIONS).map(|_| None).collect();
    for (p, bucket) in build_buckets.drain(..).enumerate() {
        if bucket.total_rows() == 0 {
            continue;
        }
        if is_spilled[p] {
            spilled_build[p] = Some(bucket);
            stats.spilled_partitions += 1;
        } else {
            stats.resident_partitions += 1;
            bucket.drain_batches_into(&flat_right, budget_acct.as_ref(), |b| {
                resident_batches.push(b);
                Ok(())
            })?;
        }
    }
    drop(build_stage_res);

    let mut seq = 0u64;
    let mut probe_store = RadixPartitionStore::new(
        &flat_left,
        SPILL_PARTITIONS,
        budget.register_default_reservation(),
    );
    let any_spilled = is_spilled.iter().any(|&s| s);

    // Phase 2 — Round 0 (`ProbeAndSpill`): probe resident partitions on-the-fly, scatter spilled.
    {
        let mut resident_artifact = (!resident_batches.is_empty())
            .then(|| {
                JoinBuildArtifact::build_from_batches(
                    &resident_batches,
                    &flat_right,
                    spec,
                    seed,
                    budget,
                    Some(exec),
                )
            })
            .transpose()?;
        if let Some(art) = resident_artifact.as_mut() {
            art.table
                .set_global_mark_flags(build_null_rows_exist, global_build_non_empty);
        }
        drop(resident_batches);

        let mut gate = SelectivityGate::new();
        let mut out_q = VecDeque::new();
        let (mut res_idx, mut spill_idx, mut spill_h) = (
            Vec::with_capacity(BATCH_SIZE),
            Vec::with_capacity(BATCH_SIZE),
            Vec::with_capacity(BATCH_SIZE),
        );

        for pb in left_batches {
            if cancel.is_cancelled() {
                return Err(EngineError::Cancelled);
            }
            if pb.is_empty() {
                continue;
            }
            res_idx.clear();
            spill_idx.clear();
            spill_h.clear();
            let sel = pb.sel.as_deref();
            for i in 0..pb.len() {
                let phys = sel.map_or(i, |s| s[i] as usize);
                let h = hash_batch_key_cols(pb, phys, &spec.left_keys, seed);
                if any_spilled && is_spilled[(h >> SPILL_PART_SHIFT) as usize] {
                    spill_idx.push(phys as u32);
                    spill_h.push(h);
                } else {
                    res_idx.push(phys as u32);
                }
            }
            for chunk in res_idx.chunks(BATCH_SIZE) {
                let sub = gather_to_owned_batch(pb, chunk);
                if let Some(art) = &resident_artifact {
                    probe_batch_into_chunks(
                        art,
                        &sub,
                        &mut gate,
                        &mut seq,
                        budget_acct.as_ref(),
                        &mut out_q,
                    )?;
                    while let Some(ob) = out_q.pop_front() {
                        sink.push_batch(ob)?;
                    }
                } else {
                    emit_probe_against_empty_build(
                        &sub,
                        &flat_right,
                        spec,
                        build_null_rows_exist,
                        global_build_non_empty,
                        &mut seq,
                        sink,
                    )?;
                }
            }
            for (idx_chunk, h_chunk) in spill_idx.chunks(BATCH_SIZE).zip(spill_h.chunks(BATCH_SIZE))
            {
                let sub = gather_to_owned_batch(pb, idx_chunk);
                probe_store.push_batch_with_hashes(&sub, h_chunk, Some(&spilled_counter))?;
            }
        }
        if let Some(art) = &resident_artifact {
            for ub in
                collect_unmatched_build_batches(art, &flat_left, &mut seq, budget_acct.as_ref())?
            {
                sink.push_batch(ub)?;
            }
        }
    }

    if any_spilled {
        probe_store.flush_in_memory_to_spill(Some(&spilled_counter))?;
    }
    let (probe_buckets, probe_stage_res) = probe_store.into_parts();
    drop(probe_stage_res);

    let ctx = SpillCtx {
        left_schema: &flat_left,
        right_schema: &flat_right,
        right_row_w,
        spec,
        global_build_has_null: build_null_rows_exist,
        global_build_non_empty,
        budget,
        budget_acct: budget_acct.as_ref(),
        spilled_counter: &spilled_counter,
        exec,
        cancel,
    };

    for (b_bucket, p_bucket) in spilled_build.into_iter().zip(probe_buckets) {
        if b_bucket.is_some() || p_bucket.total_rows() > 0 {
            process_spilled_partition(
                &ctx, b_bucket, p_bucket, seed, 0, &mut seq, &mut stats, sink,
            )?;
        }
    }
    stats.spilled_bytes = spilled_counter.load(Ordering::Relaxed);
    Ok(stats)
}

fn emit_probe_against_empty_build(
    probe: &OwnedBatch,
    right_schema: &[LogicalType],
    spec: &JoinSpec,
    global_build_has_null: bool,
    global_build_non_empty: bool,
    seq: &mut u64,
    sink: &mut dyn BatchSink,
) -> Result<(), EngineError> {
    let n = probe.len();
    if n == 0 {
        return Ok(());
    }
    let mut out = match spec.kind {
        JoinKind::Anti => probe.clone(),
        JoinKind::Left | JoinKind::Full | JoinKind::Single => {
            let mut o = probe.clone();
            append_null_cols(&mut o, right_schema);
            o
        }
        JoinKind::Mark => {
            let mut o = probe.clone();
            let sel = probe.sel.as_deref();
            let key_col = &probe.columns[spec.left_keys[0]];
            let null_eq0 = spec.key_null_eq(0);
            let marks: Vec<Option<bool>> = (0..n)
                .map(|i| {
                    if null_eq0 {
                        Some(false)
                    } else if global_build_has_null
                        || (global_build_non_empty
                            && col_row_is_null(key_col, sel.map_or(i, |s| s[i] as usize)))
                    {
                        None
                    } else {
                        Some(false)
                    }
                })
                .collect();
            o.columns.push(build_mark_column(&marks));
            o
        }
        _ => return Ok(()),
    };
    out.batch_seq = *seq;
    *seq += 1;
    sink.push_batch(out)
}

#[allow(clippy::too_many_arguments)]
fn process_spilled_partition(
    ctx: &SpillCtx<'_>,
    b_bucket: Option<RadixBucket>,
    p_bucket: RadixBucket,
    seed: u64,
    depth: u32,
    seq: &mut u64,
    stats: &mut JoinStats,
    sink: &mut dyn BatchSink,
) -> Result<(), EngineError> {
    if ctx.cancel.is_cancelled() {
        return Err(EngineError::Cancelled);
    }
    let Some(b_bucket) = b_bucket.filter(|b| b.total_rows() > 0) else {
        return p_bucket.drain_batches_into(ctx.left_schema, ctx.budget_acct, |pb| {
            emit_probe_against_empty_build(
                &pb,
                ctx.right_schema,
                ctx.spec,
                ctx.global_build_has_null,
                ctx.global_build_non_empty,
                seq,
                sink,
            )
        });
    };
    let b_rows = b_bucket.total_rows();
    if p_bucket.total_rows() == 0 {
        if matches!(ctx.spec.kind, JoinKind::Right | JoinKind::Full) {
            let layout = RowLayout::new(ctx.right_schema);
            b_bucket.drain_batches_into(ctx.right_schema, ctx.budget_acct, |bb| {
                let mut store = RowBlockStore::new(layout.clone());
                let mut rids = Vec::with_capacity(bb.len());
                for i in 0..bb.len() {
                    rids.push(store.append_row(&bb, i)?);
                }
                let out =
                    build_null_left_batch(ctx.left_schema, &store, &rids, *seq, ctx.budget_acct)?;
                *seq += 1;
                sink.push_batch(out)
            })?;
        }
        return Ok(());
    }

    let safe_cap = ((ctx.budget.limit() * 60) / 100).max(32 * 1024);
    if estimate_build_artifact_bytes(b_rows, ctx.right_row_w) <= safe_cap {
        let mut b_batches = Vec::new();
        b_bucket.drain_batches_into(ctx.right_schema, ctx.budget_acct, |bb| {
            b_batches.push(bb);
            Ok(())
        })?;
        let mut art = JoinBuildArtifact::build_from_batches(
            &b_batches,
            ctx.right_schema,
            ctx.spec,
            seed,
            ctx.budget,
            Some(ctx.exec),
        )?;
        art.table
            .set_global_mark_flags(ctx.global_build_has_null, ctx.global_build_non_empty);
        drop(b_batches);

        let mut gate = SelectivityGate::new();
        let mut out_q = VecDeque::new();
        p_bucket.drain_batches_into(ctx.left_schema, ctx.budget_acct, |pb| {
            if ctx.cancel.is_cancelled() {
                return Err(EngineError::Cancelled);
            }
            probe_batch_into_chunks(&art, &pb, &mut gate, seq, ctx.budget_acct, &mut out_q)?;
            while let Some(ob) = out_q.pop_front() {
                sink.push_batch(ob)?;
            }
            Ok(())
        })?;
        for ub in collect_unmatched_build_batches(&art, ctx.left_schema, seq, ctx.budget_acct)? {
            sink.push_batch(ub)?;
        }
        return Ok(());
    }

    // Partition exceeds `safe_cap`: sub-partition to classify uniform vs `>= 80%` heavy-hitter skew.
    let sub_seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15u64.wrapping_mul(u64::from(depth) + 1));
    let mut sub_build = RadixPartitionStore::new(
        ctx.right_schema,
        SPILL_PARTITIONS,
        ctx.budget.register_default_reservation(),
    );
    b_bucket.drain_batches_into(ctx.right_schema, ctx.budget_acct, |bb| {
        sub_build.push_batch_by_keys(
            &bb,
            &ctx.spec.right_keys,
            sub_seed,
            Some(ctx.spilled_counter),
        )
    })?;
    let max_sub = sub_build
        .buckets()
        .iter()
        .map(RadixBucket::total_rows)
        .max()
        .unwrap_or(0);
    let is_skewed =
        max_sub.saturating_mul(SKEW_THRESHOLD_DEN) >= b_rows.saturating_mul(SKEW_THRESHOLD_NUM);
    sub_build.flush_in_memory_to_spill(Some(ctx.spilled_counter))?;
    let (sub_b_buckets, b_res) = sub_build.into_parts();
    drop(b_res);

    if !is_skewed && depth < 2 {
        stats.recursive_repartitions += 1;
        let mut sub_probe = RadixPartitionStore::new(
            ctx.left_schema,
            SPILL_PARTITIONS,
            ctx.budget.register_default_reservation(),
        );
        p_bucket.drain_batches_into(ctx.left_schema, ctx.budget_acct, |pb| {
            sub_probe.push_batch_by_keys(
                &pb,
                &ctx.spec.left_keys,
                sub_seed,
                Some(ctx.spilled_counter),
            )
        })?;
        sub_probe.flush_in_memory_to_spill(Some(ctx.spilled_counter))?;
        let (sub_p_buckets, p_res) = sub_probe.into_parts();
        drop(p_res);
        for (sb, sp) in sub_b_buckets.into_iter().zip(sub_p_buckets) {
            let sb_opt = (sb.total_rows() > 0).then_some(sb);
            if sb_opt.is_some() || sp.total_rows() > 0 {
                process_spilled_partition(ctx, sb_opt, sp, sub_seed, depth + 1, seq, stats, sink)?;
            }
        }
        return Ok(());
    }

    // `>= 80%` Heavy-Hitter Skew (or max depth): horizontal chunk-sliced rounds.
    stats.horizontal_skew_rounds += 1;
    let kind = ctx.spec.kind;
    let mut probe_spool = BatchSpool::new(
        ctx.left_schema.to_vec(),
        ctx.budget.register_default_reservation(),
    );
    let mut total_probe_rows = 0usize;
    let mut left_delim_once =
        (kind == JoinKind::LeftDelim).then(|| LeftDelimDedup::new(ctx.left_schema, seed));
    p_bucket.drain_batches_into(ctx.left_schema, ctx.budget_acct, |pb| {
        if let Some(dedup) = left_delim_once.as_mut() {
            let mut keep = Vec::with_capacity(pb.len());
            for i in 0..pb.len() {
                if dedup.insert_if_new(&pb, i, &ctx.spec.left_keys, &ctx.spec.null_eq)? {
                    keep.push(i as u32);
                }
            }
            for chunk in keep.chunks(BATCH_SIZE) {
                total_probe_rows += chunk.len();
                let sub = gather_to_owned_batch(&pb, chunk);
                probe_spool.push(sub, Some(ctx.spilled_counter))?;
            }
            Ok(())
        } else {
            total_probe_rows += pb.len();
            probe_spool.push(pb, Some(ctx.spilled_counter))
        }
    })?;
    drop(left_delim_once);

    let words = total_probe_rows.div_ceil(64);
    let mut hs = HorizState {
        matched_bits: if matches!(
            kind,
            JoinKind::Left
                | JoinKind::Full
                | JoinKind::Semi
                | JoinKind::Anti
                | JoinKind::Mark
                | JoinKind::Single
        ) {
            vec![0u64; words]
        } else {
            Vec::new()
        },
        mark_null_bits: if kind == JoinKind::Mark {
            vec![0u64; words]
        } else {
            Vec::new()
        },
        single_counts: if kind == JoinKind::Single {
            vec![0u8; total_probe_rows]
        } else {
            Vec::new()
        },
    };

    let avail = ctx.budget.limit().saturating_sub(ctx.budget.used());
    let chunk_cap = ((avail * 35) / 100).max(32 * 1024);
    let mut chunk_rows = (chunk_cap / (ctx.right_row_w + 32)).clamp(128, 16_384);
    while chunk_rows > 128 && estimate_build_artifact_bytes(chunk_rows, ctx.right_row_w) > chunk_cap
    {
        chunk_rows /= 2;
    }

    let mut right_delim_once =
        (kind == JoinKind::RightDelim).then(|| LeftDelimDedup::new(ctx.right_schema, seed));
    let mut cur_chunk = RowBlockStore::new(RowLayout::new(ctx.right_schema));
    for sb in sub_b_buckets {
        sb.drain_batches_into(ctx.right_schema, ctx.budget_acct, |bb| {
            for i in 0..bb.len() {
                if let Some(dedup) = right_delim_once.as_mut()
                    && !dedup.insert_if_new(&bb, i, &ctx.spec.right_keys, &ctx.spec.null_eq)?
                {
                    continue;
                }
                let _ = cur_chunk.append_row(&bb, i)?;
                if cur_chunk.len() >= chunk_rows {
                    let ready = core::mem::replace(
                        &mut cur_chunk,
                        RowBlockStore::new(RowLayout::new(ctx.right_schema)),
                    );
                    run_horizontal_chunk(
                        ctx,
                        ready,
                        &probe_spool,
                        &mut hs,
                        seed,
                        seq,
                        stats,
                        sink,
                    )?;
                }
            }
            Ok(())
        })?;
    }
    drop(right_delim_once);
    if !cur_chunk.is_empty() {
        run_horizontal_chunk(
            ctx,
            cur_chunk,
            &probe_spool,
            &mut hs,
            seed,
            seq,
            stats,
            sink,
        )?;
    }

    // Final probe sweep for unmatched probe rows (`Left`/`Full`/`Anti`/`Single`) or `Mark`.
    if matches!(
        kind,
        JoinKind::Left | JoinKind::Full | JoinKind::Anti | JoinKind::Mark | JoinKind::Single
    ) {
        let mut base = 0usize;
        for pb in &probe_spool.materialize_batches()? {
            let n = pb.len();
            if kind == JoinKind::Mark {
                let marks: Vec<Option<bool>> = (0..n)
                    .map(|i| {
                        let g = base + i;
                        let bit = 1u64 << (g & 63);
                        if (hs.matched_bits[g >> 6] & bit) != 0 {
                            Some(true)
                        } else if (hs.mark_null_bits[g >> 6] & bit) != 0 {
                            None
                        } else {
                            Some(false)
                        }
                    })
                    .collect();
                let mut out = pb.clone();
                out.columns.push(build_mark_column(&marks));
                out.batch_seq = *seq;
                *seq += 1;
                sink.push_batch(out)?;
            } else {
                let unm: Vec<u32> = (0..n)
                    .filter(|&i| {
                        let g = base + i;
                        (hs.matched_bits[g >> 6] & (1u64 << (g & 63))) == 0
                    })
                    .map(|i| i as u32)
                    .collect();
                for chunk in unm.chunks(BATCH_SIZE) {
                    let mut out = gather_to_owned_batch(pb, chunk);
                    if kind != JoinKind::Anti {
                        append_null_cols(&mut out, ctx.right_schema);
                    }
                    out.batch_seq = *seq;
                    *seq += 1;
                    sink.push_batch(out)?;
                }
            }
            base += n;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_horizontal_chunk(
    ctx: &SpillCtx<'_>,
    store: RowBlockStore,
    probe_spool: &BatchSpool,
    hs: &mut HorizState,
    seed: u64,
    seq: &mut u64,
    stats: &mut JoinStats,
    sink: &mut dyn BatchSink,
) -> Result<(), EngineError> {
    stats.horizontal_chunks += 1;
    let (mut table, _) = JoinHashTable::build(&store, ctx.spec, seed, false, None)?;
    table.set_global_mark_flags(ctx.global_build_has_null, ctx.global_build_non_empty);
    let pin_bytes = store
        .estimated_bytes()
        .saturating_add(table.index_memory_bytes())
        .min(ctx.budget.limit().saturating_sub(ctx.budget.used()));
    let art = JoinBuildArtifact {
        store,
        table,
        spec: ctx.spec.clone(),
        build_schema: ctx.right_schema.to_vec(),
        dynamic_filter: None,
        left_delim: None,
        _pinned_res: ctx.budget.reserve_pinned(pin_bytes)?,
    };
    let kind = ctx.spec.kind;
    let mark_build = matches!(kind, JoinKind::Right | JoinKind::Full);
    let mut cand_rids = Vec::with_capacity(8);
    let (mut out_l, mut out_r) = (
        Vec::with_capacity(BATCH_SIZE),
        Vec::with_capacity(BATCH_SIZE),
    );
    let mut base = 0usize;

    for pb in &probe_spool.materialize_batches()? {
        if ctx.cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        out_l.clear();
        out_r.clear();
        for i in 0..pb.len() {
            let g = base + i;
            art.table
                .probe_row_matches(&art.store, pb, i, ctx.spec, &mut cand_rids);
            let res_null = filter_residual_candidates(
                pb,
                i,
                &art.store,
                &mut cand_rids,
                ctx.spec,
                ctx.budget_acct,
            )?;
            if kind == JoinKind::Mark
                && (res_null
                    || (cand_rids.is_empty()
                        && art.table.probe_mark_has_null_match(
                            &art.store,
                            pb,
                            i,
                            ctx.spec,
                            ctx.budget_acct,
                        )?))
            {
                hs.mark_null_bits[g >> 6] |= 1u64 << (g & 63);
            }
            if cand_rids.is_empty() {
                continue;
            }
            let bit = 1u64 << (g & 63);
            match kind {
                JoinKind::Semi => {
                    if (hs.matched_bits[g >> 6] & bit) == 0 {
                        hs.matched_bits[g >> 6] |= bit;
                        out_l.push(i as u32);
                    }
                }
                JoinKind::Anti | JoinKind::Mark => hs.matched_bits[g >> 6] |= bit,
                JoinKind::Single => {
                    let next_c = hs.single_counts[g].saturating_add(cand_rids.len().min(2) as u8);
                    if next_c > 1 {
                        return Err(EngineError::CardinalityViolation(
                            "single join matched more than one build row",
                        ));
                    }
                    hs.single_counts[g] = next_c;
                    hs.matched_bits[g >> 6] |= bit;
                    out_l.push(i as u32);
                    out_r.push(Some(cand_rids[0]));
                    if out_l.len() >= BATCH_SIZE {
                        let b = materialize_join_chunk(
                            pb,
                            &out_l,
                            &art.store,
                            &out_r,
                            *seq,
                            ctx.budget_acct,
                        )?;
                        *seq += 1;
                        sink.push_batch(b)?;
                        out_l.clear();
                        out_r.clear();
                    }
                }
                _ => {
                    if matches!(kind, JoinKind::Left | JoinKind::Full) {
                        hs.matched_bits[g >> 6] |= bit;
                    }
                    for &rid in &cand_rids {
                        if mark_build {
                            art.table.mark_matched(rid);
                        }
                        out_l.push(i as u32);
                        out_r.push(Some(rid));
                        if out_l.len() >= BATCH_SIZE {
                            let b = materialize_join_chunk(
                                pb,
                                &out_l,
                                &art.store,
                                &out_r,
                                *seq,
                                ctx.budget_acct,
                            )?;
                            *seq += 1;
                            sink.push_batch(b)?;
                            out_l.clear();
                            out_r.clear();
                        }
                    }
                }
            }
        }
        if !out_l.is_empty() {
            if kind == JoinKind::Semi {
                for chunk in out_l.chunks(BATCH_SIZE) {
                    let mut b = gather_to_owned_batch(pb, chunk);
                    b.batch_seq = *seq;
                    *seq += 1;
                    sink.push_batch(b)?;
                }
            } else {
                for (l_ch, r_ch) in out_l.chunks(BATCH_SIZE).zip(out_r.chunks(BATCH_SIZE)) {
                    let b =
                        materialize_join_chunk(pb, l_ch, &art.store, r_ch, *seq, ctx.budget_acct)?;
                    *seq += 1;
                    sink.push_batch(b)?;
                }
            }
        }
        base += pb.len();
    }
    for ub in collect_unmatched_build_batches(&art, ctx.left_schema, seq, ctx.budget_acct)? {
        sink.push_batch(ub)?;
    }
    Ok(())
}
