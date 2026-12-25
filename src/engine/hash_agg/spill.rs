//! Columnar sorted partial-run spilling and bounded-memory k-way external sort-merge
//! aggregation backed by [`RowBlockStore`] and shared `sort` run-merge primitives.

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::AtomicU64;

use crate::host::{CancelToken, SpillIo};
use crate::ir::{AggOp, CmpMode, SortKey};
use crate::model::columnar::{BATCH_SIZE, BudgetAccount, LogicalType, OwnedBatch, VectorBatch};

use super::super::EngineError;
use super::super::budget::{BudgetPool, MemoryReservation};
use super::super::pipeline::BatchSink;
use super::super::row_store::{
    MultiplexedSpillAppender, ROW_BLOCK_BYTES, RowBlockStore, RowLayout,
};
use super::super::sort::{
    gather_to_owned_batches_chunked, open_sorted_run_merge, reduce_spill_runs_multipass,
    sort_dense_indices, spill_chunk_rows_for_budget,
};
use super::super::spill::SpillSegment;
use super::state::{AggStateKind, GroupAggStates};

pub(super) type SpillRun = SpillSegment;

fn partial_sort_keys(n_keys: usize) -> Vec<SortKey> {
    (0..=n_keys).map(SortKey::asc).collect()
}

/// Sorts a dense columnar partial batch by `(hash, key_cols...)` and appends it as one
/// [`SpillRun`] into `appender` (sharing 1 OS file descriptor).
pub(super) fn write_sorted_partial_run(
    batch: OwnedBatch,
    n_keys: usize,
    chunk_rows: usize,
    appender: &mut MultiplexedSpillAppender,
    spill_io: &Arc<dyn SpillIo>,
    spilled_counter: &AtomicU64,
) -> Result<Option<SpillRun>, EngineError> {
    if batch.is_empty() {
        return Ok(None);
    }
    let sort_keys = partial_sort_keys(n_keys);
    let order = sort_dense_indices(&batch, &sort_keys, CmpMode::JqTotalOrder)?;
    let chunks = gather_to_owned_batches_chunked(&batch, &order, chunk_rows);
    let seg = appender.append_batches(&chunks, spill_io, Some(spilled_counter))?;
    Ok((seg.len > 0).then_some(seg))
}

#[allow(clippy::too_many_arguments)]
fn merge_partial_run_group(
    runs: &[SpillRun],
    key_prefix_schema: &[LogicalType],
    ops: &[AggOp],
    agg_kinds: &[AggStateKind],
    out_agg_schema: Option<&[LogicalType]>,
    out_chunk_rows: usize,
    budget: &BudgetPool,
    cancel: &dyn CancelToken,
    mut on_batch: impl FnMut(OwnedBatch) -> Result<(), EngineError>,
) -> Result<(), EngineError> {
    if runs.is_empty() {
        return Ok(());
    }
    let n_keys = key_prefix_schema.len() - 1;
    let sort_keys = partial_sort_keys(n_keys);
    let key_col_indices: Vec<usize> = (0..=n_keys).collect();
    let track_bufs = budget.limit() >= 4096;
    let (reader_res, mut cursors, mut rheap) =
        open_sorted_run_merge(runs, &sort_keys, CmpMode::JqTotalOrder, budget, track_bufs)?;

    let max_blk = (budget.limit() / 4).clamp(256, ROW_BLOCK_BYTES);
    let mut key_store = RowBlockStore::with_heap_block_bytes(
        RowLayout::with_block_bytes(key_prefix_schema, max_blk),
        max_blk,
    );
    let mut key_res = budget.register_reservation(0);
    let budget_acct: Option<Arc<dyn BudgetAccount>> = (out_agg_schema.is_none() && track_bufs)
        .then(|| Arc::new(budget.clone()) as Arc<dyn BudgetAccount>);
    let mut agg_states = GroupAggStates::from_kinds(ops, agg_kinds);
    let mut cur_group: Option<(super::super::row_store::RowId, u32)> = None;

    let flush_pending = |key_store: &mut RowBlockStore,
                         key_res: &mut MemoryReservation,
                         agg_states: &mut GroupAggStates,
                         on_batch: &mut dyn FnMut(OwnedBatch) -> Result<(), EngineError>|
     -> Result<(), EngineError> {
        let n = key_store.len();
        if n == 0 {
            return Ok(());
        }
        let mut kb = key_store.drain_to_batch(0, budget_acct.as_ref())?;
        key_res.set_usage(0)?;
        let prev = core::mem::replace(agg_states, GroupAggStates::from_kinds(ops, agg_kinds));
        let columns = if let Some(agg_out_ty) = out_agg_schema {
            let mut cols = kb.columns.split_off(1);
            for (c, ty) in prev.cols.into_iter().zip(agg_out_ty.iter()) {
                cols.push(c.into_column(ty.clone()));
            }
            cols
        } else {
            kb.columns.extend(prev.into_partial_columns());
            kb.columns
        };
        on_batch(VectorBatch {
            columns,
            sel: None,
            raw_len: n,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        })
    };

    while !rheap.heap.is_empty() {
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        let (batch, phys) = cursors[rheap.heap[0]].current_batch_and_phys().unwrap();
        let gid = if let Some((rid, gid)) = cur_group
            && key_store.eq_row_vs_batch(rid, batch, phys, &key_col_indices)
        {
            gid
        } else {
            let over_budget =
                !key_store.is_empty() && key_res.set_usage(key_store.estimated_bytes()).is_err();
            if key_store.len() >= out_chunk_rows || over_budget {
                flush_pending(&mut key_store, &mut key_res, &mut agg_states, &mut on_batch)?;
            }
            let rid = key_store.append_row(batch, phys)?;
            let need = key_store.estimated_bytes();
            if key_res.set_usage(need).is_err() && !track_bufs {
                let avail = budget.spillable_headroom();
                let _ = key_res.set_usage(need.min(avail));
            }
            let gid = (key_store.len() - 1) as u32;
            agg_states.push_empty_group();
            cur_group = Some((rid, gid));
            gid
        };
        agg_states.merge_partial_columns(
            &batch.columns[1 + n_keys..],
            Some(&[phys as u32]),
            &[gid],
        );
        rheap.advance_root(&mut cursors)?;
    }

    flush_pending(&mut key_store, &mut key_res, &mut agg_states, &mut on_batch)?;
    drop((key_res, cursors, reader_res));
    Ok(())
}

/// Bounded-memory multi-pass `k`-way external sort-merge over sorted partial [`SpillRun`]s,
/// collapsing consecutive identical keys in `O(1)` memory and streaming output batches every
/// [`BATCH_SIZE`] groups directly into `sink`.
#[allow(clippy::too_many_arguments)]
pub(super) fn external_sort_merge_runs_into_sink(
    runs: Vec<SpillRun>,
    key_types: &[LogicalType],
    ops: &[AggOp],
    agg_kinds: &[AggStateKind],
    out_schema: &[LogicalType],
    budget: &BudgetPool,
    spilled_counter: &AtomicU64,
    cancel: &dyn CancelToken,
    seq_start: &mut u64,
    sink: &mut dyn BatchSink,
) -> Result<(), EngineError> {
    if runs.is_empty() {
        return Ok(());
    }
    let mut key_prefix_schema = Vec::with_capacity(1 + key_types.len());
    key_prefix_schema.push(LogicalType::UInt64);
    key_prefix_schema.extend(key_types.iter().cloned());
    let pass_chunk_rows = spill_chunk_rows_for_budget(out_schema, budget.limit());
    let runs =
        reduce_spill_runs_multipass(runs, budget, Some(spilled_counter), cancel, |chunk, w| {
            merge_partial_run_group(
                chunk,
                &key_prefix_schema,
                ops,
                agg_kinds,
                None,
                pass_chunk_rows,
                budget,
                cancel,
                |b| w.write_batch(&b),
            )
        })?;
    let n_keys = key_types.len();
    merge_partial_run_group(
        &runs,
        &key_prefix_schema,
        ops,
        agg_kinds,
        Some(&out_schema[n_keys..]),
        BATCH_SIZE,
        budget,
        cancel,
        |mut b| {
            b.batch_seq = *seq_start;
            *seq_start += 1;
            sink.push_batch(b)
        },
    )
}
