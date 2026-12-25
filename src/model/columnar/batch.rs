//! Vectorized morsel batch ([`VectorBatch`]) with zero-copy buffer ownership, selection vectors,
//! adaptive row compaction, and dead-buffer compaction.

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use super::variant::DenseUnionData;
use super::{
    BudgetAccount, BufferBacking, ColumnData, ColumnVector, LogicalType, StringView, TrackedBuf,
    ValidityBitmap,
};

/// Maximum byte length of a single packed buffer created by [`VectorBatch::compact_dead_buffers`],
/// guaranteeing every Arrow `StringView` offset stays strictly below `i32::MAX`.
const MAX_PACK_BUF_BYTES: usize = 1 << 30;

/// Owned `'static` [`VectorBatch`] suitable for cross-thread pipelines and streaming sources.
pub type OwnedBatch = VectorBatch<'static>;

/// A 2,048-row-scale columnar batch carrying typed columns, shared backing buffers, an optional
/// selection vector, and an elidable per-row `outlier_mask`.
#[derive(Debug, Clone)]
pub struct VectorBatch<'src> {
    /// Typed column vectors in schema order.
    pub columns: Vec<ColumnVector>,
    /// Shared backing buffers referenced by out-of-line [`StringView`] entries.
    pub buffers: Vec<BufferBacking<'src>>,
    /// Optional row selection vector (`None` = contiguous `0..raw_len`).
    pub sel: Option<Vec<u32>>,
    /// Unfiltered physical row count across all columns.
    pub raw_len: usize,
    /// Monotonic batch sequence number for deterministic order preservation.
    pub batch_seq: u64,
    /// Elidable per-row outlier bitset (`1` = outlier row requiring VM fallback, `None` = 0 B
    /// overhead when all rows conform to the columnar fast path).
    pub outlier_mask: Option<ValidityBitmap>,
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<VectorBatch<'static>>();
};

fn count_live_view_bytes(col: &ColumnVector, sel: Option<&[u32]>, raw_len: usize) -> usize {
    match &col.data {
        ColumnData::StringView(views) => {
            let mut live = 0usize;
            match sel {
                Some(indices) => {
                    for &r in indices {
                        let idx = r as usize;
                        if let Some(sv) = views.get(idx)
                            && col.is_valid(idx)
                            && !sv.is_inline()
                        {
                            live = live.saturating_add(sv.len());
                        }
                    }
                }
                None => {
                    let limit = raw_len.min(views.len());
                    for (idx, sv) in views[..limit].iter().enumerate() {
                        if col.is_valid(idx) && !sv.is_inline() {
                            live = live.saturating_add(sv.len());
                        }
                    }
                }
            }
            live
        }
        ColumnData::Dictionary { values, .. } => count_live_view_bytes(values, None, values.len()),
        ColumnData::Variant(d) => d
            .children
            .iter()
            .map(|c| count_live_view_bytes(c, None, c.len()))
            .fold(0usize, usize::saturating_add),
        _ => 0,
    }
}

struct PackCtx<'a, 'src> {
    old_bufs: &'a [BufferBacking<'src>],
    new_bufs: Vec<BufferBacking<'src>>,
    cur_buf: Vec<u8>,
    budget: Option<&'a Arc<dyn BudgetAccount>>,
    remaining_reserved: usize,
}

impl<'src> PackCtx<'_, 'src> {
    fn flush(&mut self) {
        if self.cur_buf.is_empty() {
            return;
        }
        let flushed = core::mem::take(&mut self.cur_buf);
        if let Some(acct) = self.budget {
            let len = flushed.len();
            self.remaining_reserved = self.remaining_reserved.saturating_sub(len);
            self.new_bufs.push(BufferBacking::from_tracked(Arc::new(
                TrackedBuf::with_budget(flushed, len, Arc::clone(acct)),
            )));
        } else {
            self.new_bufs.push(BufferBacking::from_vec(flushed));
        }
    }

    fn pack_one(&mut self, sv: StringView) -> StringView {
        if sv.is_inline() {
            return sv;
        }
        let bytes = sv.as_bytes(self.old_bufs);
        if !self.cur_buf.is_empty()
            && self.cur_buf.len().saturating_add(bytes.len()) > MAX_PACK_BUF_BYTES
        {
            self.flush();
        }
        let buf_idx =
            u32::try_from(self.new_bufs.len()).expect("packed buffer count exceeds u32::MAX");
        let offset =
            u32::try_from(self.cur_buf.len()).expect("packed buffer offset exceeds u32::MAX");
        self.cur_buf.extend_from_slice(bytes);
        sv.with_loc(buf_idx, offset)
    }

    fn rewrite_column(&mut self, col: &mut ColumnVector, sel: Option<&[u32]>, raw_len: usize) {
        let state = col.state().clone();
        match &mut col.data {
            ColumnData::StringView(views) => {
                if let Some(indices) = sel {
                    let mut active = vec![false; views.len()];
                    for &r in indices {
                        if let Some(slot) = active.get_mut(r as usize) {
                            *slot = true;
                        }
                    }
                    for (idx, sv) in views.iter_mut().enumerate() {
                        *sv = if active[idx] && state.is_valid(idx) {
                            self.pack_one(*sv)
                        } else {
                            StringView::EMPTY
                        };
                    }
                } else {
                    for (idx, sv) in views.iter_mut().enumerate() {
                        *sv = if idx < raw_len && state.is_valid(idx) {
                            self.pack_one(*sv)
                        } else {
                            StringView::EMPTY
                        };
                    }
                }
            }
            ColumnData::Dictionary { values, .. } => {
                let vlen = values.len();
                self.rewrite_column(values, None, vlen);
            }
            ColumnData::Variant(d) => {
                let d: &mut DenseUnionData = d;
                for child in &mut d.children {
                    let clen = child.len();
                    self.rewrite_column(child, None, clen);
                }
            }
            _ => {}
        }
    }
}

fn clear_non_inline_views(col: &mut ColumnVector) {
    match &mut col.data {
        ColumnData::StringView(views) => {
            for sv in views.iter_mut() {
                if !sv.is_inline() {
                    *sv = StringView::EMPTY;
                }
            }
        }
        ColumnData::Dictionary { values, .. } => clear_non_inline_views(values),
        ColumnData::Variant(d) => {
            for c in &mut d.children {
                clear_non_inline_views(c);
            }
        }
        _ => {}
    }
}

impl<'src> VectorBatch<'src> {
    /// Allocates an empty batch with columns matching `schema` and reserved per-column `capacity`.
    #[must_use]
    pub fn new_with_schema(schema: &[LogicalType], capacity: usize) -> Self {
        let columns = schema
            .iter()
            .cloned()
            .map(|ty| ColumnVector::new_empty(ty, capacity))
            .collect();
        Self {
            columns,
            buffers: Vec::new(),
            sel: None,
            raw_len: 0,
            batch_seq: 0,
            outlier_mask: None,
        }
    }

    /// Resets row data, selection vector, outlier mask, and backing buffers while preserving
    /// allocated `Vec` capacities for zero-allocation worker-local batch reuse.
    pub fn clear_for_reuse(&mut self) {
        for col in &mut self.columns {
            col.clear_for_reuse();
        }
        self.buffers.clear();
        self.sel = None;
        self.raw_len = 0;
        self.outlier_mask = None;
    }

    /// Returns `true` if any row in this batch is marked as an outlier (`outlier_mask` allocated
    /// and contains at least one set bit).
    #[inline]
    #[must_use]
    pub fn has_outliers(&self) -> bool {
        self.outlier_mask
            .as_ref()
            .is_some_and(|bm| bm.count_valid() > 0)
    }

    /// Returns `true` if physical row `row` is marked as an outlier.
    #[inline]
    #[must_use]
    pub fn is_outlier(&self, row: usize) -> bool {
        self.outlier_mask
            .as_ref()
            .is_some_and(|bm| row < bm.len() && bm.is_valid(row))
    }

    /// Marks physical row `row` as an outlier, lazily allocating `outlier_mask` on first call.
    #[inline]
    pub fn mark_outlier(&mut self, row: usize) {
        let target_len = self.raw_len.max(row + 1);
        let bm = self
            .outlier_mask
            .get_or_insert_with(|| ValidityBitmap::all_null(target_len));
        while bm.len() < target_len {
            bm.push(false);
        }
        bm.set_valid(row);
    }

    /// Returns the number of active rows (`sel.len()` if a selection vector is active, else
    /// `raw_len`).
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.sel.as_ref().map_or(self.raw_len, Vec::len)
    }

    /// Returns the unfiltered physical row count.
    #[inline]
    #[must_use]
    pub const fn raw_len(&self) -> usize {
        self.raw_len
    }

    /// Returns `true` if there are zero active rows.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Attaches a selection vector of physical row indices into `0..self.raw_len`.
    #[inline]
    pub fn apply_selection(&mut self, sel: Vec<u32>) {
        debug_assert!(
            sel.iter().all(|&r| (r as usize) < self.raw_len),
            "selection index out of bounds for raw_len={}",
            self.raw_len
        );
        self.sel = Some(sel);
    }

    /// Materializes any active selection vector into every column, dropping `sel` back to `None`.
    pub fn compact(&mut self) {
        if let Some(sel) = self.sel.take() {
            for col in &mut self.columns {
                col.compact_by_sel(&sel);
            }
            if let Some(bm) = &self.outlier_mask {
                let c = bm.compact_by_sel(&sel);
                self.outlier_mask = (c.count_valid() > 0).then_some(c);
            }
            self.raw_len = sel.len();
        }
    }

    /// Compacts the batch when a selection vector is active and
    /// `active * threshold_den < raw_len * threshold_num` (for example, `(1, 4)` compacts when
    /// fewer than 25% of rows remain active). Returns `true` if compaction ran.
    pub fn compact_if_sparse(&mut self, threshold_num: usize, threshold_den: usize) -> bool {
        if self.sel.is_none() || threshold_den == 0 {
            return false;
        }
        if self.len().saturating_mul(threshold_den) < self.raw_len.saturating_mul(threshold_num) {
            self.compact();
            true
        } else {
            false
        }
    }

    /// Rewrites live out-of-line (`> 12 B`) [`StringView`] payloads into a fresh owned buffer when
    /// `live_bytes * 4 < backing_bytes`, releasing dead input/decode backing memory.
    ///
    /// Preserves any [`BudgetAccount`] already attached to this batch's owned backing buffers.
    /// Returns `true` if backing buffers were compacted.
    pub fn compact_dead_buffers(&mut self) -> bool {
        self.compact_dead_buffers_with_budget(None)
    }

    /// Rewrites live out-of-line (`> 12 B`) [`StringView`] payloads into fresh owned buffer(s)
    /// when `live_bytes * 4 < backing_bytes`, reserving the packed byte length against `budget`
    /// when provided (or against any [`BudgetAccount`] already attached to this batch's owned
    /// backing buffers when `budget` is `None`).
    ///
    /// Returns `false` without mutating views or buffers if compaction is unnecessary or if the
    /// budget denies the reservation.
    pub fn compact_dead_buffers_with_budget(
        &mut self,
        budget: Option<&Arc<dyn BudgetAccount>>,
    ) -> bool {
        let backing_bytes: usize = self.buffers.iter().map(BufferBacking::len).sum();
        if backing_bytes == 0 {
            return false;
        }
        let sel_slice = self.sel.as_deref();
        let mut live_bytes = 0usize;
        for col in &self.columns {
            live_bytes =
                live_bytes.saturating_add(count_live_view_bytes(col, sel_slice, self.raw_len));
        }
        if live_bytes.saturating_mul(4) >= backing_bytes {
            return false;
        }
        if live_bytes == 0 {
            for col in &mut self.columns {
                clear_non_inline_views(col);
            }
            self.buffers.clear();
            return true;
        }

        let inherited = if budget.is_none() {
            self.buffers
                .iter()
                .find_map(BufferBacking::budget_account)
                .cloned()
        } else {
            None
        };
        let eff_budget = budget.or(inherited.as_ref());

        let mut remaining_reserved = 0usize;
        if let Some(acct) = eff_budget {
            if !acct.try_reserve(live_bytes) {
                return false;
            }
            remaining_reserved = live_bytes;
        }

        let mut ctx = PackCtx {
            old_bufs: &self.buffers,
            new_bufs: Vec::new(),
            cur_buf: Vec::with_capacity(live_bytes.min(MAX_PACK_BUF_BYTES)),
            budget: eff_budget,
            remaining_reserved,
        };
        let raw_len = self.raw_len;
        for col in &mut self.columns {
            ctx.rewrite_column(col, sel_slice, raw_len);
        }
        ctx.flush();
        if let Some(acct) = eff_budget
            && ctx.remaining_reserved > 0
        {
            acct.release(ctx.remaining_reserved);
        }
        self.buffers = ctx.new_bufs;
        true
    }

    /// Appends a backing buffer to this batch and returns its Arrow-compatible `u32` buffer index.
    ///
    /// # Panics
    /// Panics if the batch would exceed `i32::MAX` backing buffers.
    #[inline]
    pub fn push_buffer(&mut self, buf: BufferBacking<'src>) -> u32 {
        let idx = u32::try_from(self.buffers.len()).expect("buffer index exceeds u32::MAX");
        assert!(idx <= i32::MAX as u32, "buffer index exceeds i32::MAX");
        self.buffers.push(buf);
        idx
    }

    /// Converts all borrowed backing buffers into owned `'static` buffers, reserving their byte
    /// lengths against `budget` when provided; already-owned buffers transfer with zero copies.
    ///
    /// Returns `None` if `budget` denies a reservation (rolling back any reservations already
    /// acquired by this call).
    #[must_use]
    pub fn into_owned_with_budget(
        self,
        budget: Option<&Arc<dyn BudgetAccount>>,
    ) -> Option<OwnedBatch> {
        let mut buffers = Vec::with_capacity(self.buffers.len());
        for buf in self.buffers {
            buffers.push(buf.into_owned_with_budget(budget)?);
        }
        Some(VectorBatch {
            columns: self.columns,
            buffers,
            sel: self.sel,
            raw_len: self.raw_len,
            batch_seq: self.batch_seq,
            outlier_mask: self.outlier_mask,
        })
    }

    /// Converts all borrowed backing buffers into owned `'static` buffers; already-owned buffers
    /// transfer with zero copies.
    #[must_use]
    pub fn into_owned(self) -> OwnedBatch {
        let buffers = self
            .buffers
            .into_iter()
            .map(BufferBacking::into_owned)
            .collect();
        VectorBatch {
            columns: self.columns,
            buffers,
            sel: self.sel,
            raw_len: self.raw_len,
            batch_seq: self.batch_seq,
            outlier_mask: self.outlier_mask,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::columnar::{ScalarValue, ValidityBitmap};

    #[test]
    fn batch_reuse_selection_compaction_and_into_owned() {
        let mut batch = VectorBatch::new_with_schema(&[LogicalType::Int64, LogicalType::Utf8], 16);
        let big = b"0123456789_long_string_payload_keep_me____padding_padding_padding_padding_padding_padding_padding_padding";
        let buf_idx = batch.push_buffer(BufferBacking::Borrowed(big));

        if let ColumnData::FlatI64(nums) = &mut batch.columns[0].data {
            nums.extend_from_slice(&[10, 20, 30, 40, 50, 60, 70, 80]);
        }
        if let ColumnData::StringView(views) = &mut batch.columns[1].data {
            for i in 0..8 {
                if i == 2 {
                    views.push(StringView::new_outline(&big[0..20], buf_idx, 0));
                } else {
                    views.push(StringView::new_inline(b"short"));
                }
            }
        }
        let mut bm = ValidityBitmap::all_valid(8);
        bm.set_null(5);
        batch.columns[0].set_arrow_validity(Some(bm));
        batch.raw_len = 8;
        assert_eq!(batch.len(), 8);

        // Selection with 3/8 active (37.5%): threshold 1/4 should NOT compact.
        batch.apply_selection(vec![0, 2, 5]);
        assert_eq!(batch.len(), 3);
        assert!(!batch.compact_if_sparse(1, 4));
        assert!(batch.sel.is_some());

        // Selection with 1/8 active (12.5%): threshold 1/4 SHOULD compact.
        batch.apply_selection(vec![2]);
        assert!(batch.compact_if_sparse(1, 4));
        assert!(batch.sel.is_none());
        assert_eq!(batch.raw_len(), 1);
        assert_eq!(batch.len(), 1);
        // Null row 5 was dropped, so column 0 recovers the all-valid fast path.
        assert!(batch.columns[0].is_fast_all_valid());
        assert_eq!(
            batch.columns[0].slice_row_scalar(0, &batch.buffers),
            ScalarValue::Int64(30)
        );
        assert_eq!(
            batch.columns[1].slice_row_scalar(0, &batch.buffers),
            ScalarValue::Utf8(alloc::string::String::from("0123456789_long_stri"))
        );

        // Live bytes = 20 vs backing = 105 (20 * 4 = 80 < 105) -> compact_dead_buffers rewrites.
        assert!(batch.compact_dead_buffers());
        assert_eq!(batch.buffers.len(), 1);
        assert_eq!(batch.buffers[0].len(), 20);
        assert_eq!(
            batch.columns[1].slice_row_scalar(0, &batch.buffers),
            ScalarValue::Utf8(alloc::string::String::from("0123456789_long_stri"))
        );
        // Second call is a no-op since backing is now 100% live.
        assert!(!batch.compact_dead_buffers());

        // Convert to OwnedBatch and verify reuse keeps capacity.
        let mut owned: OwnedBatch = batch.into_owned();
        assert_eq!(
            owned.columns[1].slice_row_scalar(0, &owned.buffers),
            ScalarValue::Utf8(alloc::string::String::from("0123456789_long_stri"))
        );
        let cap0 = match &owned.columns[0].data {
            ColumnData::FlatI64(v) => v.capacity(),
            _ => unreachable!(),
        };
        owned.clear_for_reuse();
        assert!(owned.is_empty());
        assert_eq!(owned.raw_len(), 0);
        assert!(owned.buffers.is_empty());
        let cap0_after = match &owned.columns[0].data {
            ColumnData::FlatI64(v) => v.capacity(),
            _ => unreachable!(),
        };
        assert_eq!(cap0, cap0_after);
    }

    #[test]
    fn compact_dead_buffers_with_budget_preserves_tracking_and_handles_denial() {
        use core::sync::atomic::{AtomicUsize, Ordering};

        struct CappedBudget {
            limit: usize,
            used: AtomicUsize,
        }
        impl BudgetAccount for CappedBudget {
            fn try_reserve(&self, bytes: usize) -> bool {
                let mut cur = self.used.load(Ordering::Relaxed);
                loop {
                    let Some(next) = cur.checked_add(bytes) else {
                        return false;
                    };
                    if next > self.limit {
                        return false;
                    }
                    match self.used.compare_exchange_weak(
                        cur,
                        next,
                        Ordering::AcqRel,
                        Ordering::Relaxed,
                    ) {
                        Ok(_) => return true,
                        Err(actual) => cur = actual,
                    }
                }
            }
            fn release(&self, bytes: usize) {
                self.used.fetch_sub(bytes, Ordering::AcqRel);
            }
        }

        // Backing buffer is 200 bytes; 1 live out-of-line string is 20 bytes (20*4 < 200).
        let big = b"0123456789_keep_this____________________________________________________________________________________________________________________________________________________________________________________";
        assert_eq!(big.len(), 200);

        // 1. Borrowed -> into_owned_with_budget -> compact_dead_buffers_with_budget -> drop.
        let budget = Arc::new(CappedBudget {
            limit: 256,
            used: AtomicUsize::new(0),
        });
        let acct: Arc<dyn BudgetAccount> = Arc::clone(&budget) as Arc<dyn BudgetAccount>;

        let mut b = VectorBatch::new_with_schema(&[LogicalType::Utf8], 4);
        let idx = b.push_buffer(BufferBacking::Borrowed(big));
        if let ColumnData::StringView(v) = &mut b.columns[0].data {
            v.push(StringView::new_outline(&big[0..20], idx, 0));
        }
        b.raw_len = 1;

        let mut owned = b.into_owned_with_budget(Some(&acct)).unwrap();
        assert_eq!(budget.used.load(Ordering::Acquire), 200);

        // Calling `compact_dead_buffers()` (None) inherits the tracked buffer's BudgetAccount
        // instead of dropping tracked bytes to 0!
        assert!(owned.compact_dead_buffers());
        assert_eq!(budget.used.load(Ordering::Acquire), 20);
        assert_eq!(
            owned.columns[0].slice_row_scalar(0, &owned.buffers),
            ScalarValue::Utf8(alloc::string::String::from("0123456789_keep_this"))
        );
        drop(owned);
        assert_eq!(budget.used.load(Ordering::Acquire), 0);

        // 2. Budget denial skips compaction without corrupting StringViews.
        let tight = Arc::new(CappedBudget {
            limit: 205, // holds initial 200 B, denies extra 20 B temporary packed buffer
            used: AtomicUsize::new(0),
        });
        let tight_acct: Arc<dyn BudgetAccount> = Arc::clone(&tight) as Arc<dyn BudgetAccount>;
        let mut b2 = VectorBatch::new_with_schema(&[LogicalType::Utf8], 2);
        let idx2 = b2.push_buffer(BufferBacking::Borrowed(big));
        if let ColumnData::StringView(v) = &mut b2.columns[0].data {
            v.push(StringView::new_outline(&big[0..20], idx2, 0));
        }
        b2.raw_len = 1;

        let mut owned2 = b2.into_owned_with_budget(Some(&tight_acct)).unwrap();
        assert_eq!(tight.used.load(Ordering::Acquire), 200);
        assert!(!owned2.compact_dead_buffers_with_budget(Some(&tight_acct)));
        assert_eq!(tight.used.load(Ordering::Acquire), 200);
        assert_eq!(
            owned2.columns[0].slice_row_scalar(0, &owned2.buffers),
            ScalarValue::Utf8(alloc::string::String::from("0123456789_keep_this"))
        );
        drop(owned2);
        assert_eq!(tight.used.load(Ordering::Acquire), 0);
    }
}
