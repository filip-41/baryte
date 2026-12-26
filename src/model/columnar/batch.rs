//! Vectorized morsel batch ([`VectorBatch`]) with per-column buffer ownership, selection vectors,
//! adaptive row compaction, dead-buffer compaction, and self-contained [`OutlierRows`].

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use super::vector::compact_views_and_buffers;
use super::{
    BudgetAccount, BufferBacking, BufferBackingList, ColumnVector, LogicalType, StringView,
    ValidityBitmap,
};

/// Owned `'static` [`VectorBatch`] suitable for cross-thread pipelines and streaming sources.
pub type OwnedBatch = VectorBatch<'static>;

/// Composite monotonic batch sequence `(source_seq, sub_seq)` preserving deterministic global
/// order across parallel 1:N expansions (e.g., VM yield splitting and batch coalescing).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BatchSeq(pub u64, pub u32);

impl BatchSeq {
    /// Creates a composite [`BatchSeq`] from a primary `source_seq` and secondary `sub_seq`.
    #[inline]
    #[must_use]
    pub const fn new(source_seq: u64, sub_seq: u32) -> Self {
        Self(source_seq, sub_seq)
    }

    /// Creates a [`BatchSeq`] with `sub_seq == 0`.
    #[inline]
    #[must_use]
    pub const fn from_seq(source_seq: u64) -> Self {
        Self(source_seq, 0)
    }
}

/// Sparse captured raw outlier rows paired with their own backing buffers.
#[derive(Debug, Clone, Default)]
pub struct OutlierRows<'src> {
    /// Sorted `(physical_row_idx, raw_record_view)` entries pointing into [`Self::buffers`].
    pub entries: Vec<(u32, StringView)>,
    /// Backing buffers referenced by out-of-line [`StringView`] entries in [`Self::entries`].
    pub buffers: BufferBackingList<'src>,
}

impl<'src> OutlierRows<'src> {
    crate::model::ref_getters! {
        /// Returns the number of outlier row entries.
        fn len -> usize = |s| s.entries.len();
        /// Returns `true` if no outlier rows are stored.
        fn is_empty -> bool = |s| s.entries.is_empty();
    }

    /// Records a raw outlier [`StringView`] for physical `row` (keeping `entries` sorted).
    #[inline]
    pub fn push_row(&mut self, row: u32, raw_view: StringView) {
        if self.entries.last().is_none_or(|&(r, _)| r < row) {
            self.entries.push((row, raw_view));
        } else {
            match self.entries.binary_search_by_key(&row, |&(r, _)| r) {
                Ok(pos) => self.entries[pos].1 = raw_view,
                Err(pos) => self.entries.insert(pos, (row, raw_view)),
            }
        }
    }

    /// Looks up the captured raw record bytes for physical `row`, if present.
    #[inline]
    #[must_use]
    pub fn raw_bytes(&self, row: u32) -> Option<&[u8]> {
        let pos = self.entries.binary_search_by_key(&row, |&(r, _)| r).ok()?;
        Some(self.entries[pos].1.as_bytes(self.buffers.as_slice()))
    }

    /// Compacts `entries` against selection vector `sel`, returning `None` if empty.
    #[must_use]
    pub fn compact_by_sel(&self, sel: &[u32]) -> Option<Self> {
        let entries: Vec<_> = sel
            .iter()
            .enumerate()
            .filter_map(|(dst, &src)| {
                self.entries
                    .binary_search_by_key(&src, |&(r, _)| r)
                    .ok()
                    .map(|pos| (dst as u32, self.entries[pos].1))
            })
            .collect();
        (!entries.is_empty()).then_some(Self {
            entries,
            buffers: self.buffers.clone(),
        })
    }

    /// Rewrites live outlier buffers when `< 25%` of backing bytes are referenced.
    pub(crate) fn compact_dead_buffers_with_budget(
        &mut self,
        sel: Option<&[u32]>,
        raw_len: usize,
        budget: Option<&Arc<dyn BudgetAccount>>,
    ) -> bool {
        if self.buffers.is_empty() {
            return false;
        }
        let active_rows = sel.map(|indices| {
            let mut m = vec![false; raw_len];
            for &r in indices {
                if let Some(s) = m.get_mut(r as usize) {
                    *s = true;
                }
            }
            m
        });
        let mut views: Vec<StringView> = self.entries.iter().map(|&(_, sv)| sv).collect();
        let mut val = ValidityBitmap::all_valid(views.len());
        for (i, &(row, _)) in self.entries.iter().enumerate() {
            let keep = active_rows.as_ref().map_or((row as usize) < raw_len, |m| {
                m.get(row as usize).copied().unwrap_or(false)
            });
            if !keep {
                val.set_null(i);
            }
        }
        let n_views = views.len();
        let changed = compact_views_and_buffers(
            &mut views,
            &mut self.buffers,
            (!val.all_are_valid()).then_some(&val),
            None,
            n_views,
            StringView::EMPTY,
            budget,
        );
        if changed {
            for ((_, dst), src) in self.entries.iter_mut().zip(views) {
                *dst = src;
            }
        }
        changed
    }

    /// Converts all borrowed outlier buffers into owned `'static` buffers.
    #[must_use]
    pub(crate) fn into_owned_with_budget(
        self,
        budget: Option<&Arc<dyn BudgetAccount>>,
    ) -> Option<OutlierRows<'static>> {
        Some(OutlierRows {
            entries: self.entries,
            buffers: self.buffers.into_owned_with_budget(budget)?,
        })
    }
}

/// A 2,048-row-scale columnar batch carrying self-contained typed columns, an optional selection
/// vector, an elidable per-row `outlier_mask`, and optional sparse raw [`OutlierRows`].
#[derive(Debug, Clone)]
pub struct VectorBatch<'src> {
    /// Typed column vectors in schema order (each owning its own backing buffers).
    pub columns: Vec<ColumnVector<'src>>,
    /// Optional row selection vector (`None` = contiguous `0..raw_len`).
    pub sel: Option<Vec<u32>>,
    /// Unfiltered physical row count across all columns.
    pub raw_len: usize,
    /// Monotonic primary batch sequence number for deterministic order preservation.
    pub batch_seq: u64,
    /// Secondary sub-batch sequence number ordering 1:N expansions within the same `batch_seq`.
    pub batch_sub_seq: u32,
    /// Elidable per-row outlier bitset (`1` = outlier row requiring VM fallback).
    pub outlier_mask: Option<ValidityBitmap>,
    /// Sparse `(row_idx, raw_record_view)` entries owning their own backing buffers.
    pub outlier_rows: Option<OutlierRows<'src>>,
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<VectorBatch<'static>>();
};

impl<'src> VectorBatch<'src> {
    /// Constructs a dense batch (`sel == None`, no outliers) from `columns`, `raw_len`, and `batch_seq`.
    #[inline]
    #[must_use]
    pub const fn dense(columns: Vec<ColumnVector<'src>>, raw_len: usize, batch_seq: u64) -> Self {
        Self {
            columns,
            sel: None,
            raw_len,
            batch_seq,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        }
    }

    /// Allocates an empty batch with columns matching `schema` and reserved per-column `capacity`.
    #[must_use]
    pub fn new_with_schema(schema: &[LogicalType], capacity: usize) -> Self {
        Self {
            columns: schema
                .iter()
                .cloned()
                .map(|ty| ColumnVector::new_empty(ty, capacity))
                .collect(),
            sel: None,
            raw_len: 0,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        }
    }

    /// Returns this batch's composite [`BatchSeq`] (`(batch_seq, batch_sub_seq)`).
    #[inline]
    #[must_use]
    pub const fn seq(&self) -> BatchSeq {
        BatchSeq(self.batch_seq, self.batch_sub_seq)
    }

    /// Resets row data, selection vector, and outlier mask/rows while preserving `Vec` capacities.
    pub fn clear_for_reuse(&mut self) {
        for col in &mut self.columns {
            col.clear_for_reuse();
        }
        self.sel = None;
        self.raw_len = 0;
        self.batch_sub_seq = 0;
        self.outlier_mask = None;
        self.outlier_rows = None;
    }

    crate::model::ref_getters! {
        /// Returns `true` if any row in this batch is marked as an outlier.
        fn has_outliers -> bool = |s| s.outlier_mask.as_ref().is_some_and(|bm| bm.count_valid() > 0);
        /// Returns the number of active rows (`sel.len()` if a selection vector is active).
        fn len -> usize = |s| s.sel.as_ref().map_or(s.raw_len, Vec::len);
        /// Returns `true` if there are zero active rows.
        fn is_empty -> bool = |s| s.len() == 0;
    }

    /// Returns the unfiltered physical row count.
    #[inline]
    #[must_use]
    pub const fn raw_len(&self) -> usize {
        self.raw_len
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

    /// Records a sparse raw record [`StringView`] for outlier `row` (already referencing
    /// `self.outlier_rows.buffers` or inline).
    #[inline]
    pub(crate) fn record_outlier_row(&mut self, row: u32, raw_view: StringView) {
        self.outlier_rows
            .get_or_insert_with(OutlierRows::default)
            .push_row(row, raw_view);
    }

    /// Records a raw outlier byte slice together with a backing buffer when out-of-line.
    #[inline]
    pub(crate) fn record_outlier_bytes(
        &mut self,
        row: u32,
        bytes: &[u8],
        buf: BufferBacking<'src>,
    ) {
        let sv = StringView::try_new_inline(bytes).unwrap_or_else(|| {
            let orows = self.outlier_rows.get_or_insert_with(OutlierRows::default);
            let bidx = orows.buffers.push(buf);
            StringView::new_outline(bytes, bidx, 0)
        });
        self.record_outlier_row(row, sv);
    }

    /// Looks up the captured raw record bytes for outlier `row`, if present.
    #[inline]
    #[must_use]
    pub fn outlier_raw_bytes(&self, row: u32) -> Option<&[u8]> {
        self.outlier_rows.as_ref()?.raw_bytes(row)
    }

    /// Refuses export when any active row is marked as an unresolved outlier whose typed column
    /// slots hold placeholders (e.g. before Arrow C-Data FFI or Arrow IPC export).
    #[inline]
    pub fn ensure_no_outliers(&self) -> Result<(), crate::model::SourceError> {
        let active_outliers = match (&self.outlier_mask, &self.sel) {
            (None, _) => 0,
            (Some(bm), None) => bm.count_valid(),
            (Some(bm), Some(sel)) => sel
                .iter()
                .filter(|&&r| {
                    let idx = r as usize;
                    idx < bm.len() && bm.is_valid(idx)
                })
                .count(),
        };
        if active_outliers == 0 {
            return Ok(());
        }
        Err(crate::model::SourceError::new(
            "columnar",
            crate::model::SourceErrorKind::TypeMismatch,
            alloc::format!(
                "cannot export VectorBatch with {active_outliers} unresolved outlier row(s)"
            ),
        ))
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
            if let Some(old_rows) = self.outlier_rows.take() {
                self.outlier_rows = old_rows.compact_by_sel(&sel);
            }
            self.raw_len = sel.len();
        }
    }

    /// Compacts the batch when `active * threshold_den < raw_len * threshold_num`.
    #[allow(dead_code)] // Used under query-core feature slice.
    pub(crate) fn compact_if_sparse(&mut self, threshold_num: usize, threshold_den: usize) -> bool {
        if self.sel.is_some()
            && threshold_den != 0
            && self.len().saturating_mul(threshold_den) < self.raw_len.saturating_mul(threshold_num)
        {
            self.compact();
            true
        } else {
            false
        }
    }

    /// Rewrites live out-of-line (`> 12 B`) [`StringView`] payloads into fresh owned buffers when
    /// `live_bytes * 4 < backing_bytes` on any column or outlier rows.
    pub fn compact_dead_buffers(&mut self) -> bool {
        self.compact_dead_buffers_with_budget(None)
    }

    /// Rewrites live out-of-line (`> 12 B`) [`StringView`] payloads per column when
    /// `live_bytes * 4 < backing_bytes`, reserving against `budget` if provided or inherited.
    pub(crate) fn compact_dead_buffers_with_budget(
        &mut self,
        budget: Option<&Arc<dyn BudgetAccount>>,
    ) -> bool {
        let sel = self.sel.as_deref();
        let raw_len = self.raw_len;
        let mut any = false;
        for col in &mut self.columns {
            any |= col.compact_dead_buffers_with_budget(sel, raw_len, budget);
        }
        if let Some(outliers) = &mut self.outlier_rows {
            any |= outliers.compact_dead_buffers_with_budget(sel, raw_len, budget);
        }
        any
    }

    /// Returns total bytes held in budget-tracked owned buffers across all columns and outliers.
    #[allow(dead_code)]
    #[must_use]
    pub(crate) fn tracked_buffer_bytes(&self) -> usize {
        let cols: usize = self
            .columns
            .iter()
            .map(ColumnVector::tracked_buffer_bytes)
            .fold(0usize, usize::saturating_add);
        let outliers = self
            .outlier_rows
            .as_ref()
            .map_or(0, |o| o.buffers.tracked_bytes());
        cols.saturating_add(outliers)
    }

    /// Converts all borrowed per-column and outlier backing buffers into owned `'static` buffers,
    /// reserving against `budget` when provided.
    #[must_use]
    pub(crate) fn into_owned_with_budget(
        self,
        budget: Option<&Arc<dyn BudgetAccount>>,
    ) -> Option<OwnedBatch> {
        let columns = self
            .columns
            .into_iter()
            .map(|c| c.into_owned_with_budget(budget))
            .collect::<Option<Vec<_>>>()?;
        let outlier_rows = match self.outlier_rows {
            Some(o) => Some(o.into_owned_with_budget(budget)?),
            None => None,
        };
        Some(VectorBatch {
            columns,
            sel: self.sel,
            raw_len: self.raw_len,
            batch_seq: self.batch_seq,
            batch_sub_seq: self.batch_sub_seq,
            outlier_mask: self.outlier_mask,
            outlier_rows,
        })
    }

    /// Converts all borrowed backing buffers into owned `'static` buffers.
    #[must_use]
    pub fn into_owned(self) -> OwnedBatch {
        self.into_owned_with_budget(None)
            .expect("unbounded into_owned cannot fail")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::columnar::{ColumnData, ScalarValue, ValidityBitmap};

    #[test]
    fn batch_reuse_selection_compaction_and_into_owned() {
        let mut batch = VectorBatch::new_with_schema(&[LogicalType::Int64, LogicalType::Utf8], 16);
        let big = b"0123456789_long_string_payload_keep_me____padding_padding_padding_padding_padding_padding_padding_padding";

        if let ColumnData::FlatI64(nums) = &mut batch.columns[0].data {
            nums.extend_from_slice(&[10, 20, 30, 40, 50, 60, 70, 80]);
        }
        if let ColumnData::StringView { views, buffers } = &mut batch.columns[1].data {
            let buf_idx = buffers.push(BufferBacking::Borrowed(big));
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

        batch.apply_selection(vec![0, 2, 5]);
        assert_eq!(batch.len(), 3);
        assert!(!batch.compact_if_sparse(1, 4));
        assert!(batch.sel.is_some());

        batch.apply_selection(vec![2]);
        assert!(batch.compact_if_sparse(1, 4));
        assert!(batch.sel.is_none());
        assert_eq!(batch.raw_len(), 1);
        assert_eq!(batch.len(), 1);
        assert!(batch.columns[0].is_fast_all_valid());
        assert_eq!(batch.columns[0].slice_row_scalar(0), ScalarValue::Int64(30));
        assert_eq!(
            batch.columns[1].slice_row_scalar(0),
            ScalarValue::Utf8(alloc::string::String::from("0123456789_long_stri"))
        );

        assert!(batch.compact_dead_buffers());
        let ColumnData::StringView { buffers, .. } = &batch.columns[1].data else {
            unreachable!()
        };
        assert_eq!(buffers.len(), 1);
        assert_eq!(buffers[0].len(), 20);
        assert_eq!(
            batch.columns[1].slice_row_scalar(0),
            ScalarValue::Utf8(alloc::string::String::from("0123456789_long_stri"))
        );
        assert!(!batch.compact_dead_buffers());

        let mut owned: OwnedBatch = batch.into_owned();
        assert_eq!(
            owned.columns[1].slice_row_scalar(0),
            ScalarValue::Utf8(alloc::string::String::from("0123456789_long_stri"))
        );
        let cap0 = match &owned.columns[0].data {
            ColumnData::FlatI64(v) => v.capacity(),
            _ => unreachable!(),
        };
        owned.clear_for_reuse();
        assert!(owned.is_empty());
        assert_eq!(owned.raw_len(), 0);
        let ColumnData::StringView { buffers, .. } = &owned.columns[1].data else {
            unreachable!()
        };
        assert!(buffers.is_empty());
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

        let big = b"0123456789_keep_this____________________________________________________________________________________________________________________________________________________________________________________";
        assert_eq!(big.len(), 200);

        let budget = Arc::new(CappedBudget {
            limit: 256,
            used: AtomicUsize::new(0),
        });
        let acct: Arc<dyn BudgetAccount> = Arc::clone(&budget) as Arc<dyn BudgetAccount>;

        let mut b = VectorBatch::new_with_schema(&[LogicalType::Utf8], 4);
        if let ColumnData::StringView { views, buffers } = &mut b.columns[0].data {
            let idx = buffers.push(BufferBacking::Borrowed(big));
            views.push(StringView::new_outline(&big[0..20], idx, 0));
        }
        b.raw_len = 1;

        let mut owned = b.into_owned_with_budget(Some(&acct)).unwrap();
        assert_eq!(budget.used.load(Ordering::Acquire), 200);

        assert!(owned.compact_dead_buffers());
        assert_eq!(budget.used.load(Ordering::Acquire), 20);
        assert_eq!(
            owned.columns[0].slice_row_scalar(0),
            ScalarValue::Utf8(alloc::string::String::from("0123456789_keep_this"))
        );
        drop(owned);
        assert_eq!(budget.used.load(Ordering::Acquire), 0);

        let tight = Arc::new(CappedBudget {
            limit: 205,
            used: AtomicUsize::new(0),
        });
        let tight_acct: Arc<dyn BudgetAccount> = Arc::clone(&tight) as Arc<dyn BudgetAccount>;
        let mut b2 = VectorBatch::new_with_schema(&[LogicalType::Utf8], 2);
        if let ColumnData::StringView { views, buffers } = &mut b2.columns[0].data {
            let idx2 = buffers.push(BufferBacking::Borrowed(big));
            views.push(StringView::new_outline(&big[0..20], idx2, 0));
        }
        b2.raw_len = 1;

        let mut owned2 = b2.into_owned_with_budget(Some(&tight_acct)).unwrap();
        assert_eq!(tight.used.load(Ordering::Acquire), 200);
        assert!(!owned2.compact_dead_buffers_with_budget(Some(&tight_acct)));
        assert_eq!(tight.used.load(Ordering::Acquire), 200);
        assert_eq!(
            owned2.columns[0].slice_row_scalar(0),
            ScalarValue::Utf8(alloc::string::String::from("0123456789_keep_this"))
        );
        drop(owned2);
        assert_eq!(tight.used.load(Ordering::Acquire), 0);
    }

    #[test]
    fn ensure_no_outliers_guards_active_outliers_and_respects_selection() {
        let mut batch = VectorBatch::new_with_schema(&[LogicalType::Int64], 4);
        if let ColumnData::FlatI64(nums) = &mut batch.columns[0].data {
            nums.extend_from_slice(&[1, 2, 3]);
        }
        batch.raw_len = 3;
        batch.ensure_no_outliers().unwrap();

        batch.mark_outlier(1);
        let err = batch.ensure_no_outliers().unwrap_err();
        assert_eq!(err.kind, crate::model::SourceErrorKind::TypeMismatch);
        assert!(err.message.contains("1 unresolved outlier"));

        // Selection filtering out the outlier row passes; selecting it fails.
        batch.apply_selection(vec![0, 2]);
        batch.ensure_no_outliers().unwrap();

        batch.apply_selection(vec![0, 1]);
        assert!(batch.ensure_no_outliers().is_err());

        // Compacting away the outlier row clears outlier_mask and passes.
        batch.apply_selection(vec![0, 2]);
        batch.compact();
        assert!(!batch.has_outliers());
        batch.ensure_no_outliers().unwrap();
    }
}
