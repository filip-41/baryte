//! Batch coalescing operator ([`CoalesceBatches`]) targeting [`BATCH_SIZE`] rows, remapping
//! `StringView` `buf_idx` via [`BufIdxRemap`], reconciling cross-batch schema drift, and enforcing
//! lifetime-boundary `< 0.25` dead-buffer compaction strictly before stateful sinks.

use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::model::columnar::{
    BATCH_SIZE, BudgetAccount, BufIdxRemap, ColumnData, ColumnVector, NumericDriftMode,
    ValidityBitmap, VectorBatch, append_or_promote,
};

/// Accumulates small filtered or projected [`VectorBatch`]es up to `target_batch_size` (default
/// [`BATCH_SIZE`] = `2,048` rows), remapping `StringView` buffer indices and running `< 0.25`
/// dead-buffer compaction on emission.
pub struct CoalesceBatches<'src> {
    target_batch_size: usize,
    drift_mode: NumericDriftMode,
    budget: Option<Arc<dyn BudgetAccount>>,
    pending: Option<VectorBatch<'src>>,
    next_seq: u64,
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
            next_seq: 0,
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
        batch.batch_seq = self.next_seq;
        self.next_seq += 1;
        batch
    }

    /// Consumes one incoming `batch`, returning zero or more coalesced, dead-buffer-compacted batches.
    pub fn push(&mut self, mut batch: VectorBatch<'src>) -> Vec<VectorBatch<'src>> {
        let mut emitted = Vec::new();
        if batch.is_empty() {
            return emitted;
        }
        batch.compact();
        if let Some(mut acc) = self.pending.take() {
            if acc.raw_len + batch.raw_len > self.target_batch_size && acc.raw_len > 0 {
                emitted.push(self.emit(acc));
            } else {
                append_batch_into(&mut acc, batch, self.drift_mode);
                batch = acc;
            }
        }
        if batch.raw_len >= self.target_batch_size {
            emitted.push(self.emit(batch));
        } else {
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

fn remap_col_views(col: &mut ColumnVector, remap: &BufIdxRemap) {
    match &mut col.data {
        ColumnData::StringView(views) => {
            views.iter_mut().for_each(|sv| *sv = remap.remap_view(*sv))
        }
        ColumnData::Dictionary { values, .. } => remap_col_views(values, remap),
        ColumnData::Variant(d) => d
            .children
            .iter_mut()
            .for_each(|c| remap_col_views(c, remap)),
        _ => {}
    }
}

fn append_batch_into<'src>(
    dst: &mut VectorBatch<'src>,
    mut src: VectorBatch<'src>,
    drift_mode: NumericDriftMode,
) {
    debug_assert!(src.sel.is_none() && dst.columns.len() == src.columns.len());
    let (dst_prev, src_len) = (dst.raw_len, src.raw_len);
    let mut remap = BufIdxRemap::new();
    for buf in src.buffers.drain(..) {
        remap.push(dst.push_buffer(buf));
    }
    if dst.outlier_mask.is_some() || src.outlier_mask.is_some() {
        let dm = dst
            .outlier_mask
            .get_or_insert_with(|| ValidityBitmap::all_null(dst_prev));
        for r in 0..src_len {
            dm.push(
                src.outlier_mask
                    .as_ref()
                    .is_some_and(|s| r < s.len() && s.is_valid(r)),
            );
        }
    }
    for (d_col, mut s_col) in dst.columns.iter_mut().zip(src.columns) {
        if !remap.is_empty() {
            remap_col_views(&mut s_col, &remap);
        }
        append_or_promote(d_col, &s_col, drift_mode);
    }
    dst.raw_len = dst_prev + src_len;
}
