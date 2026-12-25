//! Batch coalescing operator ([`CoalesceBatches`]) targeting [`BATCH_SIZE`] rows, reconciling
//! cross-batch schema drift, sharing `Arc<ColumnVector>` dictionaries zero-copy, and enforcing
//! lifetime-boundary `< 0.25` dead-buffer compaction strictly before stateful sinks.

use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::model::columnar::{
    BATCH_SIZE, BudgetAccount, NumericDriftMode, OutlierRows, ValidityBitmap, VectorBatch,
    append_or_promote,
};

/// Accumulates small filtered or projected [`VectorBatch`]es up to `target_batch_size` (default
/// [`BATCH_SIZE`] = `2,048` rows) and runs `< 0.25` dead-buffer compaction on emission.
pub struct CoalesceBatches<'src> {
    target_batch_size: usize,
    drift_mode: NumericDriftMode,
    budget: Option<Arc<dyn BudgetAccount>>,
    pending: Option<VectorBatch<'src>>,
    pending_last_seq: u64,
    last_emitted_seq: Option<u64>,
    next_sub_seq: u32,
    /// Number of emitted batches that triggered dead-buffer compaction.
    pub dead_buffer_compactions: u64,
}

impl<'src> CoalesceBatches<'src> {
    /// Creates a new [`CoalesceBatches`] operator targeting [`BATCH_SIZE`] rows.
    #[inline]
    #[must_use]
    pub const fn new(drift_mode: NumericDriftMode) -> Self {
        Self::with_target_rows(BATCH_SIZE, drift_mode)
    }

    /// Creates a new [`CoalesceBatches`] operator targeting `target_batch_size` rows (`>= 1`).
    #[inline]
    #[must_use]
    pub const fn with_target_rows(target_batch_size: usize, drift_mode: NumericDriftMode) -> Self {
        Self {
            target_batch_size: if target_batch_size == 0 {
                1
            } else {
                target_batch_size
            },
            drift_mode,
            budget: None,
            pending: None,
            pending_last_seq: 0,
            last_emitted_seq: None,
            next_sub_seq: 0,
            dead_buffer_compactions: 0,
        }
    }

    /// Attaches a [`BudgetAccount`] for tracking dead-buffer compaction allocations.
    #[inline]
    #[must_use]
    pub fn with_budget(mut self, budget: Arc<dyn BudgetAccount>) -> Self {
        self.budget = Some(budget);
        self
    }

    fn emit(&mut self, mut batch: VectorBatch<'src>) -> VectorBatch<'src> {
        if batch.compact_dead_buffers_with_budget(self.budget.as_ref()) {
            self.dead_buffer_compactions += 1;
        }
        if self.last_emitted_seq == Some(batch.batch_seq) {
            batch.batch_sub_seq = batch.batch_sub_seq.max(self.next_sub_seq);
            self.next_sub_seq = batch.batch_sub_seq.saturating_add(1);
        } else {
            self.last_emitted_seq = Some(batch.batch_seq);
            self.next_sub_seq = batch.batch_sub_seq.saturating_add(1);
        }
        batch
    }

    /// Consumes one incoming `batch`, returning zero or more coalesced, dead-buffer-compacted batches.
    pub fn push(&mut self, mut batch: VectorBatch<'src>) -> Vec<VectorBatch<'src>> {
        let mut emitted = Vec::new();
        if batch.is_empty() {
            return emitted;
        }
        batch.compact();
        let incoming_seq = batch.batch_seq;
        if let Some(mut acc) = self.pending.take() {
            let contiguous_seq = incoming_seq == self.pending_last_seq
                || incoming_seq == self.pending_last_seq.saturating_add(1);
            if !contiguous_seq
                || (acc.raw_len + batch.raw_len > self.target_batch_size && acc.raw_len > 0)
            {
                emitted.push(self.emit(acc));
            } else {
                append_batch_into(&mut acc, batch, self.drift_mode, self.budget.as_ref());
                batch = acc;
            }
        }
        if batch.raw_len >= self.target_batch_size {
            emitted.push(self.emit(batch));
        } else {
            self.pending_last_seq = incoming_seq;
            self.pending = Some(batch);
        }
        emitted
    }

    /// Flushes any remaining buffered rows as a final dead-buffer-compacted batch.
    pub fn finish(&mut self) -> Option<VectorBatch<'src>> {
        self.pending
            .take()
            .filter(|b| !b.is_empty())
            .map(|acc| self.emit(acc))
    }
}

fn append_batch_into<'src>(
    dst: &mut VectorBatch<'src>,
    mut src: VectorBatch<'src>,
    drift_mode: NumericDriftMode,
    budget: Option<&Arc<dyn BudgetAccount>>,
) {
    debug_assert!(src.sel.is_none() && dst.columns.len() == src.columns.len());
    let (dst_prev, src_len) = (dst.raw_len, src.raw_len);
    if dst.outlier_mask.is_some() || src.outlier_mask.is_some() {
        let dm = dst
            .outlier_mask
            .get_or_insert_with(|| ValidityBitmap::all_null(dst_prev));
        while dm.len() < dst_prev {
            dm.push(false);
        }
        for r in 0..src_len {
            dm.push(
                src.outlier_mask
                    .as_ref()
                    .is_some_and(|s| r < s.len() && s.is_valid(r)),
            );
        }
    }
    if let Some(src_outliers) = src.outlier_rows.take() {
        dst.outlier_rows
            .get_or_insert_with(OutlierRows::default)
            .append_shifted(src_outliers, dst_prev as u32);
    }
    for (d_col, s_col) in dst.columns.iter_mut().zip(&src.columns) {
        append_or_promote(d_col, s_col, drift_mode, budget);
    }
    dst.raw_len = dst_prev + src_len;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::columnar::{ColumnData, ColumnVector, LogicalType};
    use alloc::vec;

    #[test]
    fn coalesce_flushes_non_adjacent_batch_seqs_and_merges_adjacent() {
        let make = |seq: u64, val: i64| VectorBatch {
            columns: vec![ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64(vec![val]),
            )],
            sel: None,
            raw_len: 1,
            batch_seq: seq,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };
        let mut coal = CoalesceBatches::with_target_rows(4, NumericDriftMode::Sql3vl);
        assert!(coal.push(make(0, 10)).is_empty());
        // Adjacent seq 1 merges into seq 0.
        assert!(coal.push(make(1, 20)).is_empty());
        // Non-adjacent seq 3 flushes [0, 1] rather than merging ahead of seq 2.
        let flushed = coal.push(make(3, 40));
        assert_eq!(flushed.len(), 1);
        assert_eq!(flushed[0].batch_seq, 0);
        assert_eq!(flushed[0].len(), 2);
        let tail = coal.finish().unwrap();
        assert_eq!(tail.batch_seq, 3);
        assert_eq!(tail.len(), 1);
    }
}
