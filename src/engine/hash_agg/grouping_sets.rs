//! Multi-set `ROLLUP` / `CUBE` / `GROUPING SETS` aggregation and `GROUPING(...)` bitmask helpers.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::AtomicU64;

use crate::host::{CancelToken, Executor};
use crate::ir::{AggOp, AggregateSpec};
use crate::model::columnar::{
    ColumnData, ColumnVector, LogicalType, OwnedBatch, ValidityBitmap, VectorBatch,
};

use super::super::EngineError;
use super::super::budget::BudgetPool;
use super::super::pipeline::BatchSink;
use super::super::sort::push_default_slot;
use super::ungrouped::UngroupedState;
use super::{WorkerGroupedState, aggregate_output_schema, merge_grouped_workers_into_sink};

/// Computes the SQL `GROUPING(mask)` bitmask integer for one grouping set `active_cols`
/// relative to `full_group_by`.
///
/// Bit `i` of `mask` selects `full_group_by[i]`; when `mask == 0`, all `full_group_by` columns
/// are included. Output bit is `1` when the column is omitted (NULL-padded) and `0` when active.
#[inline]
pub(super) fn eval_grouping_bitmask(
    full_group_by: &[usize],
    active_cols: &[usize],
    mask: u64,
) -> Result<i64, EngineError> {
    let mut out = 0u64;
    let mut bits = 0u32;
    for (i, &col) in full_group_by.iter().enumerate() {
        let selected = if mask == 0 {
            true
        } else {
            i < 64 && ((mask >> i) & 1) != 0
        };
        if selected {
            if bits >= 63 {
                return Err(EngineError::InvalidPlan(
                    "GROUPING bitmask supports at most 63 grouping columns",
                ));
            }
            let omitted = u64::from(!active_cols.contains(&col));
            out = (out << 1) | omitted;
            bits += 1;
        }
    }
    Ok(out as i64)
}

/// Computes the SQL `GROUPING(arg_0, arg_1, ...)` bitmask preserving argument order.
#[inline]
pub(super) fn eval_grouping_ordered(
    full_group_by: &[usize],
    active_cols: &[usize],
    args: &[u8],
) -> Result<i64, EngineError> {
    if args.len() > 63 {
        return Err(EngineError::InvalidPlan(
            "GROUPING bitmask supports at most 63 grouping columns",
        ));
    }
    let mut out = 0u64;
    for &gpos in args {
        let omitted = full_group_by
            .get(usize::from(gpos))
            .is_none_or(|col| !active_cols.contains(col));
        out = (out << 1) | u64::from(omitted);
    }
    Ok(out as i64)
}

enum GroupingSetSlot {
    Ungrouped(UngroupedState),
    Grouped(Box<WorkerGroupedState>, AggregateSpec),
}

/// Worker-local multi-set accumulator for `ROLLUP` / `CUBE` / `GROUPING SETS`.
pub(crate) struct WorkerGroupingSetsState {
    slots: Vec<GroupingSetSlot>,
}

impl WorkerGroupingSetsState {
    pub(crate) fn new(
        spec: &AggregateSpec,
        input_schema: &[LogicalType],
        seed: u64,
        local_ht_limit: usize,
        budget: &BudgetPool,
    ) -> Result<Self, EngineError> {
        let mut slots = Vec::with_capacity(spec.grouping_sets.len());
        for gs in &spec.grouping_sets {
            if gs.is_empty() {
                slots.push(GroupingSetSlot::Ungrouped(UngroupedState::new(
                    &spec.aggs,
                    input_schema,
                )?));
            } else {
                let sub_spec = AggregateSpec::new(gs.clone(), spec.aggs.clone());
                let w = WorkerGroupedState::new(
                    &sub_spec,
                    input_schema,
                    seed,
                    local_ht_limit,
                    budget.register_default_reservation(),
                )?;
                slots.push(GroupingSetSlot::Grouped(Box::new(w), sub_spec));
            }
        }
        Ok(Self { slots })
    }

    pub(crate) fn consume_batch(
        &mut self,
        batch: &VectorBatch<'_>,
        seed: u64,
        spilled_counter: &AtomicU64,
    ) -> Result<(), EngineError> {
        if batch.is_empty() {
            return Ok(());
        }
        for slot in &mut self.slots {
            match slot {
                GroupingSetSlot::Ungrouped(u) => u.consume_batch(batch)?,
                GroupingSetSlot::Grouped(w, sub_spec) => {
                    w.consume_batch(batch, sub_spec, seed, spilled_counter)?;
                }
            }
        }
        Ok(())
    }
}

struct GroupingSetPadSink<'a> {
    full_group_by: &'a [usize],
    active_cols: &'a [usize],
    aggs: &'a [AggOp],
    out_schema: &'a [LogicalType],
    seq: &'a mut u64,
    inner: &'a mut dyn BatchSink,
}

impl BatchSink for GroupingSetPadSink<'_> {
    fn push_batch(&mut self, batch: OwnedBatch) -> Result<(), EngineError> {
        let n = batch.len();
        if n == 0 {
            return Ok(());
        }
        let n_active = self.active_cols.len();
        let mut cols = Vec::with_capacity(self.out_schema.len());
        let mut src_cols: Vec<Option<ColumnVector<'static>>> =
            batch.columns.into_iter().map(Some).collect();

        for (gi, &gcol) in self.full_group_by.iter().enumerate() {
            if let Some(pos) = self.active_cols.iter().position(|&c| c == gcol) {
                let col_vec = if self.full_group_by[gi + 1..].contains(&gcol) {
                    src_cols[pos]
                        .as_ref()
                        .expect("active key column present")
                        .clone()
                } else {
                    src_cols[pos].take().expect("active key column present")
                };
                cols.push(col_vec);
            } else {
                let mut null_col = ColumnVector::new_empty(self.out_schema[gi].clone(), n);
                for _ in 0..n {
                    push_default_slot(&mut null_col.data);
                }
                null_col.set_arrow_validity(Some(ValidityBitmap::all_null(n)));
                cols.push(null_col);
            }
        }
        for (ai, &agg) in self.aggs.iter().enumerate() {
            match agg {
                AggOp::Grouping(mask) => {
                    let val = eval_grouping_bitmask(self.full_group_by, self.active_cols, mask)?;
                    cols.push(ColumnVector::new(
                        LogicalType::Int64,
                        ColumnData::FlatI64(vec![val; n]),
                    ));
                }
                AggOp::GroupingOrdered { args, len } => {
                    let val = eval_grouping_ordered(
                        self.full_group_by,
                        self.active_cols,
                        &args[..usize::from(len).min(args.len())],
                    )?;
                    cols.push(ColumnVector::new(
                        LogicalType::Int64,
                        ColumnData::FlatI64(vec![val; n]),
                    ));
                }
                _ => {
                    cols.push(
                        src_cols[n_active + ai]
                            .take()
                            .expect("aggregate output column present"),
                    );
                }
            }
        }
        let out = VectorBatch::dense(cols, n, *self.seq);
        *self.seq += 1;
        self.inner.push_batch(out)
    }
}

/// Merges all workers' [`WorkerGroupingSetsState`]s across every grouping set and streams
/// NULL-padded, `GROUPING(...)`-annotated batches into `sink`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn merge_grouping_sets_workers_into_sink(
    mut workers: Vec<WorkerGroupingSetsState>,
    spec: &AggregateSpec,
    input_schema: &[LogicalType],
    out_schema: &[LogicalType],
    seed: u64,
    budget: &BudgetPool,
    spilled_counter: &AtomicU64,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
    sink: &mut dyn BatchSink,
) -> Result<(), EngineError> {
    if cancel.is_cancelled() {
        return Err(EngineError::Cancelled);
    }
    let mut seq = 0u64;
    for (s_idx, gs) in spec.grouping_sets.iter().enumerate() {
        let mut pad = GroupingSetPadSink {
            full_group_by: &spec.group_by,
            active_cols: gs,
            aggs: &spec.aggs,
            out_schema,
            seq: &mut seq,
            inner: sink,
        };
        if gs.is_empty() {
            let mut combined = UngroupedState::new(&spec.aggs, input_schema)?;
            for w in &workers {
                if let GroupingSetSlot::Ungrouped(u) = &w.slots[s_idx] {
                    combined.merge(u)?;
                }
            }
            let sub_out_schema = &out_schema[spec.group_by.len()..];
            pad.push_batch(combined.finish(sub_out_schema))?;
        } else {
            let sub_spec = AggregateSpec::new(gs.clone(), spec.aggs.clone());
            let sub_out_schema = aggregate_output_schema(input_schema, &sub_spec)?;
            let mut sub_workers = Vec::with_capacity(workers.len());
            for w in &mut workers {
                if let GroupingSetSlot::Grouped(gw, _) = core::mem::replace(
                    &mut w.slots[s_idx],
                    GroupingSetSlot::Ungrouped(UngroupedState::new(&[], input_schema)?),
                ) {
                    sub_workers.push(*gw);
                }
            }
            merge_grouped_workers_into_sink(
                sub_workers,
                &sub_spec,
                input_schema,
                &sub_out_schema,
                seed,
                budget,
                spilled_counter,
                exec,
                cancel,
                &mut pad,
            )?;
        }
    }
    Ok(())
}
