//! Vectorized morsel batch ([`VectorBatch`]) with zero-copy buffer ownership, selection vectors,
//! adaptive row compaction, and dead-buffer compaction.

use alloc::vec;
use alloc::vec::Vec;

use super::{BufferBacking, ColumnData, ColumnVector, LogicalType, StringView};

/// Maximum byte length of a single packed buffer created by [`VectorBatch::compact_dead_buffers`],
/// guaranteeing every Arrow `StringView` offset stays strictly below `i32::MAX`.
const MAX_PACK_BUF_BYTES: usize = 1 << 30;

/// Owned `'static` [`VectorBatch`] suitable for cross-thread pipelines and streaming sources.
pub type OwnedBatch = VectorBatch<'static>;

/// A 2,048-row-scale columnar batch carrying typed columns, shared backing buffers, and an
/// optional selection vector.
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
        _ => 0,
    }
}

fn pack_one_view<'src>(
    sv: StringView,
    old_bufs: &[BufferBacking<'_>],
    new_bufs: &mut Vec<BufferBacking<'src>>,
    cur_buf: &mut Vec<u8>,
) -> StringView {
    if sv.is_inline() {
        return sv;
    }
    let bytes = sv.as_bytes(old_bufs);
    if !cur_buf.is_empty() && cur_buf.len().saturating_add(bytes.len()) > MAX_PACK_BUF_BYTES {
        let flushed = core::mem::take(cur_buf);
        new_bufs.push(BufferBacking::from_vec(flushed));
    }
    let buf_idx = u32::try_from(new_bufs.len()).expect("packed buffer count exceeds u32::MAX");
    let offset = u32::try_from(cur_buf.len()).expect("packed buffer offset exceeds u32::MAX");
    cur_buf.extend_from_slice(bytes);
    sv.with_loc(buf_idx, offset)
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
        ColumnData::Dictionary { values, .. } => {
            clear_non_inline_views(values);
        }
        _ => {}
    }
}

fn rewrite_column_views<'src>(
    col: &mut ColumnVector,
    sel: Option<&[u32]>,
    old_bufs: &[BufferBacking<'_>],
    new_bufs: &mut Vec<BufferBacking<'src>>,
    cur_buf: &mut Vec<u8>,
) {
    let validity = col.validity.as_ref();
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
                    let valid = validity.is_none_or(|bm| bm.is_valid(idx));
                    if active[idx] && valid {
                        *sv = pack_one_view(*sv, old_bufs, new_bufs, cur_buf);
                    } else {
                        *sv = StringView::EMPTY;
                    }
                }
            } else {
                for (idx, sv) in views.iter_mut().enumerate() {
                    let valid = validity.is_none_or(|bm| bm.is_valid(idx));
                    if valid {
                        *sv = pack_one_view(*sv, old_bufs, new_bufs, cur_buf);
                    } else {
                        *sv = StringView::EMPTY;
                    }
                }
            }
        }
        ColumnData::Dictionary { values, .. } => {
            rewrite_column_views(values, None, old_bufs, new_bufs, cur_buf);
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
        }
    }

    /// Resets row data, selection vector, and backing buffers while preserving allocated `Vec`
    /// capacities for zero-allocation worker-local batch reuse.
    pub fn clear_for_reuse(&mut self) {
        for col in &mut self.columns {
            col.clear_for_reuse();
        }
        self.buffers.clear();
        self.sel = None;
        self.raw_len = 0;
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
    /// Returns `true` if backing buffers were compacted.
    pub fn compact_dead_buffers(&mut self) -> bool {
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

        let mut new_bufs: Vec<BufferBacking<'src>> = Vec::new();
        let mut cur_buf = Vec::with_capacity(live_bytes.min(MAX_PACK_BUF_BYTES));
        for col in &mut self.columns {
            rewrite_column_views(col, sel_slice, &self.buffers, &mut new_bufs, &mut cur_buf);
        }
        if !cur_buf.is_empty() {
            new_bufs.push(BufferBacking::from_vec(cur_buf));
        }
        self.buffers = new_bufs;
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
        batch.columns[0].validity = Some(bm);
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
        assert!(batch.columns[0].validity.is_none());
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
}
