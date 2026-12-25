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

    /// Consumes one incoming `batch`, returning zero or more coalesced, dead-buffer-compacted
    /// batches.
    ///
    /// Uses adaptive chunk compaction (SIGMOD '25 threshold): dense `SelVec` batches (`>= 50%`
    /// active) avoid redundant `compact()` memcpys when passed through or held unmerged, while
    /// sparse `SelVec` batches (`< 50%` active) compact before buffering to reclaim dead rows.
    /// Exact `batch_seq` / `batch_sub_seq` ordering is always preserved.
    pub fn push(&mut self, mut batch: VectorBatch<'src>) -> Vec<VectorBatch<'src>> {
        let mut emitted = Vec::new();
        let active = batch.len();
        if active == 0 {
            return emitted;
        }
        let incoming_seq = batch.batch_seq;
        // Dense `SelVec` batch that is already >= 75% of target batch size cannot meaningfully
        // coalesce with another full-sized batch; pass it through without compacting.
        let is_dense_sel = batch.sel.is_some() && active.saturating_mul(2) >= batch.raw_len;
        if is_dense_sel && active.saturating_mul(4) >= self.target_batch_size.saturating_mul(3) {
            if let Some(acc) = self.pending.take() {
                emitted.push(self.emit(acc));
            }
            emitted.push(self.emit(batch));
            return emitted;
        }
        // Only compact sparse `SelVec` batches eagerly to drop dead rows before buffering.
        batch.compact_if_sparse(1, 2);
        if let Some(mut acc) = self.pending.take() {
            let acc_len = acc.len();
            let contiguous_seq = incoming_seq == self.pending_last_seq
                || incoming_seq == self.pending_last_seq.saturating_add(1);
            if !contiguous_seq || (acc_len + active > self.target_batch_size && acc_len > 0) {
                emitted.push(self.emit(acc));
            } else {
                acc.compact();
                batch.compact();
                append_batch_into(&mut acc, batch, self.drift_mode, self.budget.as_ref());
                batch = acc;
            }
        }
        if batch.len() >= self.target_batch_size {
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

    #[test]
    fn coalesce_adaptive_compaction_skips_dense_selvec_and_compacts_sparse() {
        let make_sel = |seq: u64, raw: usize, keep: usize| VectorBatch {
            columns: vec![ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64((0..raw as i64).collect()),
            )],
            sel: Some((0..keep as u32).collect()),
            raw_len: raw,
            batch_seq: seq,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };
        let mut coal = CoalesceBatches::with_target_rows(100, NumericDriftMode::Sql3vl);
        // 1) Dense >= 75% of target (80/100): emitted directly with `sel` intact (zero memcpy).
        let out = coal.push(make_sel(0, 100, 80));
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].len(), 80);
        assert!(out[0].sel.is_some());
        assert_eq!(out[0].batch_seq, 0);

        // 2) Sparse (20/100) + sparse (25/100): compacted and coalesced into one 45-row batch.
        assert!(coal.push(make_sel(1, 100, 20)).is_empty());
        assert!(coal.push(make_sel(2, 100, 25)).is_empty());
        // 3) Dense >= 75% (85/100) flushes pending [1, 2] first, preserving exact seq ordering.
        let out2 = coal.push(make_sel(3, 100, 85));
        assert_eq!(out2.len(), 2);
        assert_eq!(out2[0].batch_seq, 1);
        assert_eq!(out2[0].len(), 45);
        assert!(out2[0].sel.is_none());
        assert_eq!(out2[1].batch_seq, 3);
        assert_eq!(out2[1].len(), 85);
        assert!(out2[1].sel.is_some());
        assert!(coal.finish().is_none());
    }
}
