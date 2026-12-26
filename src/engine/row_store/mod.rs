//! Fixed-stride 64 KiB block-chunked row storage ([`RowLayout`], [`RowBlockStore`], [`RowId`])
//! and 1-FD multiplexed spilling backed by [`MemoryReservation`] and [`SpillBatchWriter`].

#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::sync::atomic::AtomicU64;

use crate::host::{CancelToken, Executor, IoError, SpillFile, SpillIo, SyncLock};
use crate::ir::{CmpMode, SortKey};
use crate::model::columnar::hash as col_hash;
use crate::model::columnar::{
    BudgetAccount, BufferBacking, BufferBackingList, ColumnData, ColumnVector, LogicalType,
    MAX_BUFFER_CHUNK_BYTES, OwnedBatch, ScalarValue, StringView, VARIANT_EMPTY_METADATA,
    ValidityBitmap, VariantMeta, VariantRef, VectorBatch, decode_variant_framed,
    frame_variant_into, timestamp_to_nanos, variant_enc,
};
use crate::model::value_view::ValueView;

use super::EngineError;
use super::budget::MemoryReservation;
use super::sort::{col_row_is_null, push_default_slot, push_scalar_into_col_data};
use super::spill::{
    SpillBatchReader, SpillBatchWriter, SpillSegment, decode_scalar_slice, encode_scalar_into,
};
use super::unwrap_dict_type;

/// Target fixed-stride row block size (`64 KiB`) and variable-width heap block size.
pub(crate) const ROW_BLOCK_BYTES: usize = 64 * 1024;

/// Compact 32-bit handle identifying a row inside a [`RowBlockStore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RowId(pub(crate) u32);

impl RowId {
    /// Returns the fixed-stride block index containing this row.
    #[inline]
    #[must_use]
    pub(crate) const fn block_idx(self, layout: &RowLayout) -> usize {
        (self.0 as usize) >> layout.slot_shift
    }
    /// Returns the slot index within its fixed-stride block.
    #[inline]
    #[must_use]
    pub(crate) const fn slot_in_block(self, layout: &RowLayout) -> usize {
        (self.0 as usize) & layout.slot_mask
    }
}

/// Checked `usize -> u32` conversion for [`StringView`] arena offsets (`<= MAX_BUFFER_CHUNK_BYTES`).
#[inline]
pub(crate) fn checked_arena_offset(len: usize) -> Result<u32, EngineError> {
    if len > MAX_BUFFER_CHUNK_BYTES {
        return Err(EngineError::Overflow);
    }
    u32::try_from(len).map_err(|_| EngineError::Overflow)
}

/// Appends `bytes` into `arena` as a [`StringView`], flushing `arena` into `out_bufs` before
/// exceeding [`MAX_BUFFER_CHUNK_BYTES`].
#[inline]
pub(crate) fn append_arena_view(
    bytes: &[u8],
    arena: &mut Vec<u8>,
    out_bufs: &mut BufferBackingList<'static>,
    budget: Option<&Arc<dyn BudgetAccount>>,
) -> Result<StringView, EngineError> {
    if let Some(inline) = StringView::try_new_inline(bytes) {
        return Ok(inline);
    }
    if bytes.len() > MAX_BUFFER_CHUNK_BYTES {
        return Err(EngineError::Overflow);
    }
    if !arena.is_empty() && arena.len().saturating_add(bytes.len()) > MAX_BUFFER_CHUNK_BYTES {
        flush_arena_chunk(arena, out_bufs, budget)?;
    }
    let buf_idx = u32::try_from(out_bufs.len()).map_err(|_| EngineError::Overflow)?;
    let off = checked_arena_offset(arena.len())?;
    arena.extend_from_slice(bytes);
    Ok(StringView::new_outline(bytes, buf_idx, off))
}

/// Flushes non-empty `arena` bytes into `out_bufs` as an optionally budget-tracked [`BufferBacking`].
#[inline]
pub(crate) fn flush_arena_chunk(
    arena: &mut Vec<u8>,
    out_bufs: &mut BufferBackingList<'static>,
    budget: Option<&Arc<dyn BudgetAccount>>,
) -> Result<(), EngineError> {
    if arena.is_empty() {
        return Ok(());
    }
    let bk = BufferBacking::from_vec_with_budget(core::mem::take(arena), budget)
        .ok_or(EngineError::OutOfMemory)?;
    let _ = out_bufs.push(bk);
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlotKind {
    NullOnly,
    Bool,
    I32,
    I64,
    U64,
    I128,
    F64,
    VarBytes,
    VarVariant,
    VarNested,
}

impl SlotKind {
    const fn from_type(ty: &LogicalType) -> Self {
        match ty {
            LogicalType::Null => Self::NullOnly,
            LogicalType::Bool => Self::Bool,
            LogicalType::Int32 | LogicalType::Date32 => Self::I32,
            LogicalType::Int64 | LogicalType::Timestamp64 { .. } => Self::I64,
            LogicalType::UInt64 => Self::U64,
            LogicalType::Float64 => Self::F64,
            LogicalType::Decimal { precision, .. } if *precision <= 9 => Self::I32,
            LogicalType::Decimal { precision, .. } if *precision <= 18 => Self::I64,
            LogicalType::Decimal { .. } => Self::I128,
            LogicalType::Utf8 | LogicalType::Binary => Self::VarBytes,
            LogicalType::Variant => Self::VarVariant,
            LogicalType::Struct(_) | LogicalType::List(_) => Self::VarNested,
            LogicalType::Dict { value_type, .. } => Self::from_type(value_type),
        }
    }

    const fn fixed_size(self) -> usize {
        match self {
            Self::NullOnly => 0,
            Self::Bool => 1,
            Self::I32 => 4,
            Self::I64 | Self::U64 | Self::F64 => 8,
            Self::I128 | Self::VarBytes | Self::VarVariant | Self::VarNested => 16,
        }
    }
}

#[inline(always)]
fn read_le<const N: usize>(row: &[u8], off: usize) -> [u8; N] {
    row[off..off + N].try_into().unwrap()
}
#[inline(always)]
fn write_le<const N: usize>(dst: &mut [u8], off: usize, bytes: [u8; N]) {
    dst[off..off + N].copy_from_slice(&bytes);
}
#[inline(always)]
fn read_sv(row: &[u8], off: usize) -> StringView {
    StringView::from_words_u64(
        u64::from_le_bytes(read_le(row, off)),
        u64::from_le_bytes(read_le(row, off + 8)),
    )
    .expect("valid StringView stored in RowBlockStore")
}
#[inline(always)]
fn write_sv(dst: &mut [u8], off: usize, sv: StringView) {
    let (lo, hi) = sv.words_u64();
    write_le(dst, off, lo.to_le_bytes());
    write_le(dst, off + 8, hi.to_le_bytes());
}

/// Fixed-stride binary row schema layout mapping every column to a constant byte offset within a
/// fixed-size row slot (2-bit header per column: `0` valid, `1` null, `2` absent).
#[derive(Debug, Clone)]
pub(crate) struct RowLayout {
    types: Vec<LogicalType>,
    slots: Vec<SlotKind>,
    offsets: Vec<usize>,
    stride: usize,
    slots_per_block: usize,
    slot_shift: u32,
    slot_mask: usize,
}

impl RowLayout {
    /// Builds a fixed-stride [`RowLayout`] for `schema`, unwrapping dictionary types.
    #[must_use]
    pub(crate) fn new(schema: &[LogicalType]) -> Self {
        Self::with_block_bytes(schema, ROW_BLOCK_BYTES)
    }

    /// Builds a fixed-stride [`RowLayout`] targeting at most `max_block_bytes` per fixed block.
    #[must_use]
    pub(crate) fn with_block_bytes(schema: &[LogicalType], max_block_bytes: usize) -> Self {
        let types: Vec<LogicalType> = schema.iter().map(unwrap_dict_type).collect();
        let mut cur = (types.len() * 2).div_ceil(8);
        let (mut slots, mut offsets) = (
            Vec::with_capacity(types.len()),
            Vec::with_capacity(types.len()),
        );
        for ty in &types {
            let sk = SlotKind::from_type(ty);
            slots.push(sk);
            offsets.push(cur);
            cur += sk.fixed_size();
        }
        let stride = cur.max(1);
        let raw_slots = (max_block_bytes / stride).max(1);
        let slot_shift = (usize::BITS - 1 - raw_slots.leading_zeros()).min(16);
        let slots_per_block = 1usize << slot_shift;
        Self {
            types,
            slots,
            offsets,
            stride,
            slots_per_block,
            slot_shift,
            slot_mask: slots_per_block - 1,
        }
    }

    /// Returns the power-of-two number of rows stored in each 64 KiB fixed-stride block.
    #[allow(dead_code)]
    #[inline]
    #[must_use]
    pub(crate) const fn slots_per_block(&self) -> usize {
        self.slots_per_block
    }

    /// Returns `true` when every column in this layout fits inside the fixed-stride row slot.
    #[inline]
    #[must_use]
    pub(crate) fn is_fixed_only(&self) -> bool {
        self.slots.iter().all(|s| {
            !matches!(
                s,
                SlotKind::VarBytes | SlotKind::VarVariant | SlotKind::VarNested
            )
        })
    }

    #[inline(always)]
    fn get_state(row: &[u8], col_idx: usize) -> u8 {
        let bp = col_idx * 2;
        (row[bp >> 3] >> (bp & 7)) & 0x03
    }
    #[inline(always)]
    fn set_state(row: &mut [u8], col_idx: usize, state: u8) {
        let bp = col_idx * 2;
        let (bi, sh) = (bp >> 3, bp & 7);
        row[bi] = (row[bi] & !(0x03 << sh)) | ((state & 0x03) << sh);
    }
}

/// Fixed-stride 64 KiB block-chunked row store with separate 64 KiB variable-width heap blocks
/// and shared per-column [`VariantMeta`] dictionaries.
pub(crate) struct RowBlockStore {
    layout: RowLayout,
    blocks: Vec<Vec<u8>>,
    heap_blocks: Vec<Vec<u8>>,
    heap_block_bytes: usize,
    nested_scratch: Vec<u8>,
    col_variant_meta: Vec<VariantMeta>,
    col_has_nulls: Vec<bool>,
    len: usize,
    heap_bytes: usize,
}

impl RowBlockStore {
    /// Creates an empty [`RowBlockStore`] governed by `layout`.
    #[must_use]
    pub(crate) fn new(layout: RowLayout) -> Self {
        Self::with_heap_block_bytes(layout, ROW_BLOCK_BYTES)
    }

    /// Creates an empty [`RowBlockStore`] targeting `heap_block_bytes` per variable-width heap block.
    #[must_use]
    pub(crate) fn with_heap_block_bytes(layout: RowLayout, heap_block_bytes: usize) -> Self {
        let ncols = layout.types.len();
        let col_variant_meta = (0..ncols).map(|_| VariantMeta::empty()).collect();
        Self {
            layout,
            blocks: Vec::new(),
            heap_blocks: Vec::new(),
            heap_block_bytes: heap_block_bytes.max(64),
            nested_scratch: Vec::new(),
            col_variant_meta,
            col_has_nulls: vec![false; ncols],
            len: 0,
            heap_bytes: 0,
        }
    }

    /// Builds a [`RowBlockStore`] from `batches` in deterministic order, populating disjoint
    /// 64 KiB fixed-stride blocks in parallel when the schema is fixed-width and large enough.
    pub(crate) fn from_batches_parallel(
        layout: RowLayout,
        batches: &[&VectorBatch<'_>],
        exec: Option<&dyn Executor>,
        cancel: Option<&dyn CancelToken>,
        mut on_reserve: impl FnMut(usize) -> Result<(), EngineError>,
    ) -> Result<Self, EngineError> {
        let mut total_rows = 0usize;
        let mut bases = Vec::with_capacity(batches.len());
        for b in batches {
            bases.push(total_rows);
            total_rows = total_rows.saturating_add(b.len());
        }
        if total_rows == 0 {
            return Ok(Self::new(layout));
        }
        let _ = u32::try_from(total_rows).map_err(|_| EngineError::Overflow)?;

        let direct_fixed_ok = layout.is_fixed_only()
            && total_rows >= 8_192
            && exec.is_some_and(|e| e.parallelism() > 1)
            && batches.iter().all(|b| {
                b.columns.len() >= layout.slots.len()
                    && layout.slots.iter().enumerate().all(|(c, &sk)| {
                        matches!(
                            (sk, &b.columns[c].data),
                            (SlotKind::Bool, ColumnData::FlatBool(_))
                                | (SlotKind::I32, ColumnData::FlatI32(_))
                                | (SlotKind::I64, ColumnData::FlatI64(_))
                                | (SlotKind::U64, ColumnData::FlatU64(_))
                                | (SlotKind::I128, ColumnData::FlatI128(_))
                                | (SlotKind::F64, ColumnData::FlatF64(_))
                        )
                    })
            });

        if !direct_fixed_ok {
            let mut store = Self::new(layout);
            for b in batches {
                if cancel.is_some_and(CancelToken::is_cancelled) {
                    return Err(EngineError::Cancelled);
                }
                let sel = b.sel.as_deref();
                for i in 0..b.len() {
                    let _ = store.append_row(b, sel.map_or(i, |s| s[i] as usize))?;
                }
                on_reserve(store.estimated_bytes())?;
            }
            return Ok(store);
        }

        if cancel.is_some_and(CancelToken::is_cancelled) {
            return Err(EngineError::Cancelled);
        }
        let ex = exec.unwrap();
        let spb = layout.slots_per_block;
        let stride = layout.stride;
        let num_blocks = total_rows.div_ceil(spb);
        let block_bytes = spb.checked_mul(stride).ok_or(EngineError::Overflow)?;
        let total_bytes = num_blocks
            .checked_mul(block_bytes)
            .ok_or(EngineError::Overflow)?;
        on_reserve(total_bytes)?;

        let ncols = layout.types.len();
        let block_slots: Vec<SyncLock<Vec<u8>>> =
            (0..num_blocks).map(|_| SyncLock::new(Vec::new())).collect();
        let global_nulls = SyncLock::new(vec![false; ncols]);
        let workers = ex.parallelism().min(num_blocks).max(1);

        ex.run_parallel(workers, &|wid, active| {
            let mut local_nulls = vec![false; ncols];
            let mut blk = wid;
            while blk < num_blocks {
                let row_start = blk * spb;
                let row_end = (row_start + spb).min(total_rows);
                let mut buf = vec![0u8; block_bytes];

                let mut bi = bases
                    .partition_point(|&base| base <= row_start)
                    .saturating_sub(1);
                let mut cur_row = row_start;
                while cur_row < row_end && bi < batches.len() {
                    let b = batches[bi];
                    let b_base = bases[bi];
                    let b_len = b.len();
                    if b_base + b_len <= cur_row {
                        bi += 1;
                        continue;
                    }
                    let take_start = cur_row - b_base;
                    let take_end = (row_end - b_base).min(b_len);
                    let take_n = take_end - take_start;
                    let slot_base = cur_row - row_start;
                    let sel = b.sel.as_deref();

                    for (c, local_null) in local_nulls.iter_mut().enumerate().take(ncols) {
                        let col = &b.columns[c];
                        let off = layout.offsets[c];
                        let all_valid = col.is_fast_all_valid() && col.absent().is_none();
                        macro_rules! encode_fixed {
                            ($($sk_p:ident, $var:ident => $conv:expr),+ $(,)?) => {
                                match (layout.slots[c], &col.data) {
                                    $((SlotKind::$sk_p, ColumnData::$var(v)) => {
                                        for k in 0..take_n {
                                            let phys = sel.map_or(take_start + k, |s| s[take_start + k] as usize);
                                            let rbase = (slot_base + k) * stride;
                                            if !all_valid && !col.is_valid(phys) {
                                                *local_null = true;
                                                RowLayout::set_state(
                                                    &mut buf[rbase..rbase + stride],
                                                    c,
                                                    if col.is_absent(phys) { 2 } else { 1 },
                                                );
                                            } else {
                                                write_le(&mut buf, rbase + off, ($conv)(v[phys]));
                                            }
                                        }
                                    })+
                                    _ => unreachable!("checked direct_fixed_ok"),
                                }
                            };
                        }
                        encode_fixed!(
                            Bool, FlatBool => |x: u8| [u8::from(x != 0)],
                            I32, FlatI32 => i32::to_le_bytes,
                            I64, FlatI64 => i64::to_le_bytes,
                            U64, FlatU64 => u64::to_le_bytes,
                            I128, FlatI128 => i128::to_le_bytes,
                            F64, FlatF64 => f64::to_le_bytes,
                        );
                    }

                    cur_row += take_n;
                    bi += 1;
                }
                block_slots[blk].with(|dst| *dst = buf);
                blk += active;
            }
            global_nulls.with(|gn| {
                for (d, &s) in gn.iter_mut().zip(&local_nulls) {
                    *d |= s;
                }
            });
        });

        let blocks: Vec<Vec<u8>> = block_slots.into_iter().map(SyncLock::into_inner).collect();
        let col_variant_meta = (0..ncols).map(|_| VariantMeta::empty()).collect();
        Ok(Self {
            layout,
            blocks,
            heap_blocks: Vec::new(),
            heap_block_bytes: ROW_BLOCK_BYTES,
            nested_scratch: Vec::new(),
            col_variant_meta,
            col_has_nulls: global_nulls.into_inner(),
            len: total_rows,
            heap_bytes: 0,
        })
    }

    /// Returns total rows currently stored.
    #[inline]
    #[must_use]
    pub(crate) const fn len(&self) -> usize {
        self.len
    }
    /// Returns `true` if zero rows are stored.
    #[inline]
    #[must_use]
    pub(crate) const fn is_empty(&self) -> bool {
        self.len == 0
    }
    crate::model::ref_getters! {
        pub(crate);
        /// Returns the logical column schema of stored rows.
        fn schema -> &[LogicalType] = |s| &s.layout.types;
        /// Returns estimated heap bytes currently owned by fixed blocks, variable heap blocks, and scratch.
        fn estimated_bytes -> usize = |s| {
            s.blocks.iter().map(Vec::capacity).sum::<usize>()
                + s.heap_blocks.iter().map(Vec::capacity).sum::<usize>()
                + s.nested_scratch.capacity()
        };
    }
    /// Returns the number of allocated fixed-stride row blocks.
    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Clears all stored rows and variable-width heap blocks.
    pub(crate) fn clear(&mut self) {
        self.blocks.clear();
        self.heap_blocks.clear();
        self.nested_scratch.clear();
        for m in &mut self.col_variant_meta {
            *m = VariantMeta::empty();
        }
        self.col_has_nulls.fill(false);
        self.len = 0;
        self.heap_bytes = 0;
    }

    #[inline(always)]
    fn row_slice(&self, id: RowId) -> &[u8] {
        let off = id.slot_in_block(&self.layout) * self.layout.stride;
        &self.blocks[id.block_idx(&self.layout)][off..off + self.layout.stride]
    }

    #[inline(always)]
    fn heap_slice<'a>(&'a self, sv: &'a StringView) -> &'a [u8] {
        sv.inline_bytes().unwrap_or_else(|| {
            let off = sv.offset().unwrap_or(0) as usize;
            &self.heap_blocks[sv.buf_idx().unwrap_or(0) as usize][off..off + sv.len()]
        })
    }

    #[inline(always)]
    fn decode_variant_at<'a>(&'a self, row: &'a [u8], id: RowId, c: usize) -> VariantRef<'a> {
        let sv = read_sv(row, self.layout.offsets[c]);
        let raw = if sv.is_inline() {
            let off = self.layout.offsets[c];
            &row[off + 4..off + 4 + sv.len()]
        } else {
            let off = sv.offset().unwrap_or(0) as usize;
            &self.heap_blocks[sv.buf_idx().unwrap_or(0) as usize][off..off + sv.len()]
        };
        VariantRef::decode(self.col_variant_meta[c].meta_for_row(id.0 as usize), raw)
            .unwrap_or(VariantRef::Null)
    }

    #[inline]
    fn alloc_heap_view(&mut self, bytes: &[u8]) -> Result<StringView, EngineError> {
        if let Some(inline) = StringView::try_new_inline(bytes) {
            return Ok(inline);
        }
        if bytes.len() > MAX_BUFFER_CHUNK_BYTES {
            return Err(EngineError::Overflow);
        }
        if self
            .heap_blocks
            .last()
            .is_none_or(|b| b.len().saturating_add(bytes.len()) > self.heap_block_bytes)
        {
            self.heap_blocks
                .push(Vec::with_capacity(bytes.len().max(self.heap_block_bytes)));
        }
        let b_idx = u32::try_from(self.heap_blocks.len() - 1).map_err(|_| EngineError::Overflow)?;
        let blk = self.heap_blocks.last_mut().unwrap();
        let off = checked_arena_offset(blk.len())?;
        blk.extend_from_slice(bytes);
        self.heap_bytes = self.heap_bytes.saturating_add(bytes.len());
        Ok(StringView::new_outline(bytes, b_idx, off))
    }

    #[inline]
    fn mark_null_slot(
        &mut self,
        b_idx: usize,
        byte_off: usize,
        c_idx: usize,
        row_idx: usize,
        state: u8,
    ) {
        self.col_has_nulls[c_idx] = true;
        RowLayout::set_state(
            &mut self.blocks[b_idx][byte_off..byte_off + self.layout.stride],
            c_idx,
            state,
        );
        if self.layout.slots[c_idx] == SlotKind::VarVariant {
            self.col_variant_meta[c_idx].push_row_meta(row_idx, &VARIANT_EMPTY_METADATA);
        }
    }

    /// Appends physical row `phys` of `batch`, returning its [`RowId`].
    ///
    /// Leaves store state unchanged if encoding any column fails.
    pub(crate) fn append_row(
        &mut self,
        batch: &VectorBatch<'_>,
        phys: usize,
    ) -> Result<RowId, EngineError> {
        let row_idx = self.len;
        let id = RowId(u32::try_from(row_idx).map_err(|_| EngineError::Overflow)?);
        let b_idx = id.block_idx(&self.layout);
        let prev_blocks_len = self.blocks.len();
        let prev_heap_blocks_len = self.heap_blocks.len();
        let prev_last_heap_len = self.heap_blocks.last().map_or(0, Vec::len);
        let prev_heap_bytes = self.heap_bytes;
        if b_idx >= self.blocks.len() {
            self.blocks
                .push(vec![0u8; self.layout.slots_per_block * self.layout.stride]);
        }
        let byte_off = id.slot_in_block(&self.layout) * self.layout.stride;
        self.blocks[b_idx][byte_off..byte_off + self.layout.stride].fill(0);
        for (c_idx, col) in batch
            .columns
            .iter()
            .take(self.layout.types.len())
            .enumerate()
        {
            let res = if !col.is_valid(phys) {
                self.mark_null_slot(
                    b_idx,
                    byte_off,
                    c_idx,
                    row_idx,
                    if col.is_absent(phys) { 2 } else { 1 },
                );
                Ok(())
            } else {
                self.encode_valid_col(col, phys, c_idx, row_idx, b_idx, byte_off)
            };
            if let Err(err) = res {
                self.blocks.truncate(prev_blocks_len);
                self.heap_blocks.truncate(prev_heap_blocks_len);
                if let Some(last) = self.heap_blocks.last_mut() {
                    last.truncate(prev_last_heap_len);
                }
                self.heap_bytes = prev_heap_bytes;
                for m in &mut self.col_variant_meta {
                    if row_idx == 0 {
                        *m = VariantMeta::empty();
                    } else if let VariantMeta::PerRow { views, .. } = m {
                        views.truncate(row_idx);
                    }
                }
                return Err(err);
            }
        }
        self.len += 1;
        Ok(id)
    }

    /// Appends the specified physical `phys_rows` of `batch`, returning the first [`RowId`].
    #[cfg(test)]
    pub(crate) fn append_rows(
        &mut self,
        batch: &VectorBatch<'_>,
        phys_rows: &[u32],
    ) -> Result<RowId, EngineError> {
        let first = RowId(u32::try_from(self.len).map_err(|_| EngineError::Overflow)?);
        for &r in phys_rows {
            self.append_row(batch, r as usize)?;
        }
        Ok(first)
    }

    /// Appends every active row of `batch`, returning the first [`RowId`].
    #[cfg(test)]
    pub(crate) fn append_batch(&mut self, batch: &VectorBatch<'_>) -> Result<RowId, EngineError> {
        let first = RowId(u32::try_from(self.len).map_err(|_| EngineError::Overflow)?);
        match batch.sel.as_deref() {
            Some(sel) => {
                for &r in sel {
                    self.append_row(batch, r as usize)?;
                }
            }
            None => {
                for r in 0..batch.raw_len {
                    self.append_row(batch, r)?;
                }
            }
        }
        Ok(first)
    }

    #[inline(always)]
    fn write_int_slot(
        &mut self,
        b_idx: usize,
        off: usize,
        sk: SlotKind,
        v: i128,
    ) -> Result<(), EngineError> {
        let blk = &mut self.blocks[b_idx];
        match sk {
            SlotKind::I32 => write_le(
                blk,
                off,
                i32::try_from(v)
                    .map_err(|_| EngineError::Overflow)?
                    .to_le_bytes(),
            ),
            SlotKind::I64 => write_le(
                blk,
                off,
                i64::try_from(v)
                    .map_err(|_| EngineError::Overflow)?
                    .to_le_bytes(),
            ),
            SlotKind::I128 => write_le(blk, off, v.to_le_bytes()),
            _ => unreachable!(),
        }
        Ok(())
    }

    #[inline(always)]
    fn write_heap_slot(
        &mut self,
        b_idx: usize,
        off: usize,
        bytes: &[u8],
    ) -> Result<(), EngineError> {
        let sv = self.alloc_heap_view(bytes)?;
        write_sv(&mut self.blocks[b_idx], off, sv);
        Ok(())
    }

    fn encode_valid_col(
        &mut self,
        col: &ColumnVector<'_>,
        phys: usize,
        c_idx: usize,
        row_idx: usize,
        b_idx: usize,
        byte_off: usize,
    ) -> Result<(), EngineError> {
        let (sk, off) = (
            self.layout.slots[c_idx],
            byte_off + self.layout.offsets[c_idx],
        );
        macro_rules! put_le {
            ($val:expr) => {{
                write_le(&mut self.blocks[b_idx], off, $val.to_le_bytes());
                Ok(())
            }};
        }
        match (sk, &col.data) {
            (_, ColumnData::Dictionary { keys, values }) => {
                let inner = keys.get(phys);
                if !values.is_valid(inner) {
                    self.mark_null_slot(
                        b_idx,
                        byte_off,
                        c_idx,
                        row_idx,
                        if values.is_absent(inner) { 2 } else { 1 },
                    );
                    return Ok(());
                }
                self.encode_valid_col(values, inner, c_idx, row_idx, b_idx, byte_off)
            }
            (SlotKind::NullOnly, _) => {
                self.mark_null_slot(b_idx, byte_off, c_idx, row_idx, 1);
                Ok(())
            }
            (SlotKind::Bool, ColumnData::FlatBool(v)) => {
                self.blocks[b_idx][off] = u8::from(v[phys] != 0);
                Ok(())
            }
            (SlotKind::I32, ColumnData::FlatI32(v)) => put_le!(v[phys]),
            (SlotKind::I64, ColumnData::FlatI64(v)) => put_le!(v[phys]),
            (SlotKind::U64, ColumnData::FlatU64(v)) => put_le!(v[phys]),
            (SlotKind::I128, ColumnData::FlatI128(v)) => put_le!(v[phys]),
            (SlotKind::F64, ColumnData::FlatF64(v)) => put_le!(v[phys]),
            (SlotKind::I64 | SlotKind::I128, ColumnData::FlatI32(v)) => {
                self.write_int_slot(b_idx, off, sk, i128::from(v[phys]))
            }
            (SlotKind::I32 | SlotKind::I128, ColumnData::FlatI64(v)) => {
                self.write_int_slot(b_idx, off, sk, i128::from(v[phys]))
            }
            (SlotKind::I32 | SlotKind::I64, ColumnData::FlatI128(v)) => {
                self.write_int_slot(b_idx, off, sk, v[phys])
            }
            (SlotKind::VarBytes, ColumnData::StringView { views, buffers }) => {
                self.write_heap_slot(b_idx, off, views[phys].as_bytes(buffers.as_slice()))
            }
            (SlotKind::VarVariant, ColumnData::Variant(vc)) => {
                self.col_variant_meta[c_idx].push_row_meta(row_idx, vc.meta_for_row(phys));
                self.write_heap_slot(b_idx, off, vc.raw_value(phys))
            }
            (_, ColumnData::Constant { value, .. }) => {
                self.encode_scalar(value, c_idx, row_idx, b_idx, byte_off)
            }
            _ => self.encode_scalar(
                &col.slice_row_typed_scalar(phys),
                c_idx,
                row_idx,
                b_idx,
                byte_off,
            ),
        }
    }

    fn encode_scalar(
        &mut self,
        val: &ScalarValue,
        c_idx: usize,
        row_idx: usize,
        b_idx: usize,
        byte_off: usize,
    ) -> Result<(), EngineError> {
        let (sk, off) = (
            self.layout.slots[c_idx],
            byte_off + self.layout.offsets[c_idx],
        );
        match (sk, val) {
            (_, ScalarValue::Null) | (SlotKind::NullOnly, _) => {
                self.mark_null_slot(b_idx, byte_off, c_idx, row_idx, 1);
            }
            (_, ScalarValue::Absent) => self.mark_null_slot(b_idx, byte_off, c_idx, row_idx, 2),
            (SlotKind::Bool, &ScalarValue::Bool(b)) => self.blocks[b_idx][off] = u8::from(b),
            (SlotKind::U64, &ScalarValue::UInt64(x)) => {
                write_le(&mut self.blocks[b_idx], off, x.to_le_bytes())
            }
            (SlotKind::F64, &ScalarValue::Float64(x)) => {
                write_le(&mut self.blocks[b_idx], off, x.to_le_bytes())
            }
            (SlotKind::I32 | SlotKind::I64 | SlotKind::I128, _) => {
                let Some(v) = (match *val {
                    ScalarValue::Int32(x) | ScalarValue::Date32(x) => Some(i128::from(x)),
                    ScalarValue::Int64(x) | ScalarValue::Timestamp64 { ticks: x, .. } => {
                        Some(i128::from(x))
                    }
                    ScalarValue::Int128(x) | ScalarValue::Decimal128 { value: x, .. } => Some(x),
                    _ => None,
                }) else {
                    self.mark_null_slot(b_idx, byte_off, c_idx, row_idx, 1);
                    return Ok(());
                };
                return self.write_int_slot(b_idx, off, sk, v);
            }
            (SlotKind::VarBytes, ScalarValue::Utf8(s)) => {
                return self.write_heap_slot(b_idx, off, s.as_bytes());
            }
            (SlotKind::VarBytes, ScalarValue::Binary(b)) => {
                return self.write_heap_slot(b_idx, off, b);
            }
            (SlotKind::VarVariant, ScalarValue::Variant(framed)) => {
                let (m, raw) =
                    decode_variant_framed(framed).unwrap_or((&VARIANT_EMPTY_METADATA[..], &[]));
                self.col_variant_meta[c_idx].push_row_meta(row_idx, m);
                return self.write_heap_slot(b_idx, off, raw);
            }
            (SlotKind::VarVariant, other) => {
                let mut raw = Vec::with_capacity(16);
                variant_enc::encode_scalar(&mut raw, other);
                self.col_variant_meta[c_idx].push_row_meta(row_idx, &VARIANT_EMPTY_METADATA);
                return self.write_heap_slot(b_idx, off, &raw);
            }
            (SlotKind::VarNested, other) => {
                let mut buf = core::mem::take(&mut self.nested_scratch);
                buf.clear();
                let res = encode_scalar_into(&mut buf, other)
                    .and_then(|()| self.write_heap_slot(b_idx, off, &buf));
                self.nested_scratch = buf;
                return res;
            }
            _ => self.mark_null_slot(b_idx, byte_off, c_idx, row_idx, 1),
        }
        Ok(())
    }

    #[inline]
    fn read_nested_scalar(&self, row: &[u8], c_idx: usize) -> Result<ScalarValue, EngineError> {
        let sv = read_sv(row, self.layout.offsets[c_idx]);
        decode_scalar_slice(self.heap_slice(&sv))
    }

    fn read_row_col_scalar(&self, row: &[u8], id: RowId, c: usize) -> ScalarValue {
        if let Some(v) = self.read_row_col_view(row, c) {
            return v.to_owned_scalar();
        }
        let off = self.layout.offsets[c];
        match self.layout.slots[c] {
            SlotKind::VarVariant => {
                let sv = read_sv(row, off);
                let mut framed = Vec::new();
                frame_variant_into(
                    self.col_variant_meta[c].meta_for_row(id.0 as usize),
                    self.heap_slice(&sv),
                    &mut framed,
                );
                ScalarValue::Variant(framed)
            }
            SlotKind::VarNested => self.read_nested_scalar(row, c).unwrap_or(ScalarValue::Null),
            _ => unreachable!(),
        }
    }

    /// Probes key equality between stored row `row_id` (columns `row_cols`) and physical row
    /// `phys` of `batch` (columns `batch_cols`), respecting per-key `null_eq` (`IS NOT DISTINCT FROM`).
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub(crate) fn eq_row_vs_batch_mapped(
        &self,
        row_id: RowId,
        batch: &VectorBatch<'_>,
        phys: usize,
        row_cols: &[usize],
        batch_cols: &[usize],
        null_eq: &[bool],
        default_null_eq: bool,
    ) -> bool {
        let row = self.row_slice(row_id);
        for (i, (&rc, &bc)) in row_cols.iter().zip(batch_cols).enumerate() {
            let row_null = RowLayout::get_state(row, rc) != 0;
            let col = &batch.columns[bc];
            let batch_null = col_row_is_null(col, phys);
            if row_null || batch_null {
                let neq = null_eq.get(i).copied().unwrap_or(default_null_eq);
                if !(neq && row_null && batch_null) {
                    return false;
                }
            } else if !self.eq_valid_col(row, row_id, rc, col, phys) {
                return false;
            }
        }
        true
    }

    /// Probes key equality between two stored rows on `cols`, respecting `null_eq`.
    #[must_use]
    pub(crate) fn eq_stored_rows(
        &self,
        a: RowId,
        b: RowId,
        cols: &[usize],
        null_eq: &[bool],
        default_null_eq: bool,
    ) -> bool {
        let (ra, rb) = (self.row_slice(a), self.row_slice(b));
        for (i, &c) in cols.iter().enumerate() {
            let (na, nb) = (
                RowLayout::get_state(ra, c) != 0,
                RowLayout::get_state(rb, c) != 0,
            );
            if na || nb {
                let neq = null_eq.get(i).copied().unwrap_or(default_null_eq);
                if !(neq && na && nb) {
                    return false;
                }
                continue;
            }
            let off = self.layout.offsets[c];
            let eq = match self.layout.slots[c] {
                SlotKind::NullOnly => true,
                SlotKind::Bool => ra[off] == rb[off],
                SlotKind::I32 => read_le::<4>(ra, off) == read_le::<4>(rb, off),
                SlotKind::I64 | SlotKind::U64 => read_le::<8>(ra, off) == read_le::<8>(rb, off),
                SlotKind::I128 => read_le::<16>(ra, off) == read_le::<16>(rb, off),
                SlotKind::F64 => {
                    crate::model::columnar::hash::f64_to_sortable_u64(f64::from_le_bytes(read_le(
                        ra, off,
                    ))) == crate::model::columnar::hash::f64_to_sortable_u64(f64::from_le_bytes(
                        read_le(rb, off),
                    ))
                }
                SlotKind::VarBytes => {
                    let (sa, sb) = (read_sv(ra, off), read_sv(rb, off));
                    sa.head_u64() == sb.head_u64()
                        && if sa.is_inline() {
                            sa.raw_tail() == sb.raw_tail()
                        } else {
                            self.heap_slice(&sa) == self.heap_slice(&sb)
                        }
                }
                SlotKind::VarVariant => {
                    self.decode_variant_at(ra, a, c)
                        .cmp_jq_total(&self.decode_variant_at(rb, b, c))
                        == Ordering::Equal
                }
                SlotKind::VarNested => {
                    let sa = self.read_nested_scalar(ra, c).unwrap_or(ScalarValue::Null);
                    let sb = self.read_nested_scalar(rb, c).unwrap_or(ScalarValue::Null);
                    super::eval_ops::cmp_scalars(&sa, &sb, &SortKey::asc(0), CmpMode::JqTotalOrder)
                        == Ordering::Equal
                }
            };
            if !eq {
                return false;
            }
        }
        true
    }

    /// Reads an `i64`-representable value from stored row `id`, column `c`, returning `None` if
    /// null or non-integral.
    #[inline]
    #[must_use]
    pub(crate) fn read_i64_col(&self, id: RowId, c: usize) -> Option<i64> {
        let row = self.row_slice(id);
        if RowLayout::get_state(row, c) != 0 {
            return None;
        }
        let off = self.layout.offsets[c];
        match self.layout.slots[c] {
            SlotKind::I32 => Some(i64::from(i32::from_le_bytes(read_le(row, off)))),
            SlotKind::I64 => Some(i64::from_le_bytes(read_le(row, off))),
            _ => None,
        }
    }

    /// Reads a [`ScalarValue`] from stored row `id`, column `c`.
    #[inline]
    #[must_use]
    pub(crate) fn read_scalar_col(&self, id: RowId, c: usize) -> ScalarValue {
        let row = self.row_slice(id);
        match RowLayout::get_state(row, c) {
            0 => self.read_row_col_scalar(row, id, c),
            2 => ScalarValue::Absent,
            _ => ScalarValue::Null,
        }
    }

    /// Returns `true` if column `c` of stored row `id` is null or absent.
    #[inline]
    #[must_use]
    pub(crate) fn is_null_col(&self, id: RowId, c: usize) -> bool {
        RowLayout::get_state(self.row_slice(id), c) != 0
    }

    /// Computes the unified 64-bit hash of `cols` for stored row `id` matching `hash_batch_key_cols`.
    #[must_use]
    pub(crate) fn hash_row_cols(&self, id: RowId, cols: &[usize], seed: u64) -> u64 {
        let row = self.row_slice(id);
        let hash_one = |c: usize| -> u64 {
            if RowLayout::get_state(row, c) != 0 {
                return col_hash::hash_null_key(seed);
            }
            let off = self.layout.offsets[c];
            let scale = match self.layout.types[c] {
                LogicalType::Decimal { scale, .. } => Some(scale),
                _ => None,
            };
            let hash_i64_or_dec = |v: i64| {
                scale.map_or_else(
                    || col_hash::hash_numeric_i64(v, seed),
                    |s| col_hash::hash_numeric_decimal128(i128::from(v), s, seed),
                )
            };
            match self.layout.slots[c] {
                SlotKind::NullOnly => col_hash::hash_null_key(seed),
                SlotKind::Bool => col_hash::hash_bool(row[off] != 0, seed),
                SlotKind::I32 => hash_i64_or_dec(i64::from(i32::from_le_bytes(read_le(row, off)))),
                SlotKind::I64 => {
                    let v = i64::from_le_bytes(read_le(row, off));
                    match self.layout.types[c] {
                        LogicalType::Timestamp64 { unit, .. } => {
                            col_hash::hash_numeric_decimal128(timestamp_to_nanos(v, unit), 0, seed)
                        }
                        _ => hash_i64_or_dec(v),
                    }
                }
                SlotKind::U64 => {
                    col_hash::hash_numeric_u64(u64::from_le_bytes(read_le(row, off)), seed)
                }
                SlotKind::I128 => col_hash::hash_numeric_decimal128(
                    i128::from_le_bytes(read_le(row, off)),
                    scale.unwrap_or(0),
                    seed,
                ),
                SlotKind::F64 => {
                    col_hash::hash_numeric_f64(f64::from_le_bytes(read_le(row, off)), seed)
                }
                SlotKind::VarBytes => {
                    let sv = read_sv(row, off);
                    if sv.is_inline() {
                        let (lo, hi) = sv.words_u64();
                        col_hash::hash_inline_words(lo, hi, seed)
                    } else {
                        col_hash::hash_bytes_long(self.heap_slice(&sv), seed)
                    }
                }
                SlotKind::VarVariant => self.decode_variant_at(row, id, c).hash(seed),
                SlotKind::VarNested => col_hash::hash_scalar(
                    &self.read_nested_scalar(row, c).unwrap_or(ScalarValue::Null),
                    seed,
                ),
            }
        };
        if cols.len() == 1 {
            return hash_one(cols[0]);
        }
        let mut h = seed;
        for &c in cols {
            let vh = hash_one(c);
            h = col_hash::mix64(h ^ vh.wrapping_add(0x9e37_79b9_7f4a_7c15));
        }
        h
    }

    /// Probes key equality between stored row `row_id` and physical row `phys` of `batch` across
    /// `key_cols` without decoding a full row.
    #[must_use]
    pub(crate) fn eq_row_vs_batch(
        &self,
        row_id: RowId,
        batch: &VectorBatch<'_>,
        phys: usize,
        key_cols: &[usize],
    ) -> bool {
        self.eq_row_vs_batch_mapped(row_id, batch, phys, key_cols, key_cols, &[], true)
    }

    #[inline(never)]
    fn read_row_col_view<'a>(&'a self, row: &'a [u8], c: usize) -> Option<ValueView<'a>> {
        let off = self.layout.offsets[c];
        Some(match self.layout.slots[c] {
            SlotKind::NullOnly => ValueView::Null,
            SlotKind::Bool => ValueView::Bool(row[off] != 0),
            SlotKind::I32 => {
                let v = i32::from_le_bytes(read_le(row, off));
                match self.layout.types[c] {
                    LogicalType::Date32 => ValueView::Date32(v),
                    LogicalType::Decimal { precision, scale } => {
                        ValueView::decimal128(i128::from(v), precision, scale)
                    }
                    _ => ValueView::Int32(v),
                }
            }
            SlotKind::I64 => {
                let v = i64::from_le_bytes(read_le(row, off));
                match self.layout.types[c] {
                    LogicalType::Timestamp64 { unit, tz_id } => ValueView::Timestamp64 {
                        ticks: v,
                        unit,
                        tz_id,
                    },
                    LogicalType::Decimal { precision, scale } => {
                        ValueView::decimal128(i128::from(v), precision, scale)
                    }
                    _ => ValueView::Int64(v),
                }
            }
            SlotKind::U64 => ValueView::UInt64(u64::from_le_bytes(read_le(row, off))),
            SlotKind::I128 => {
                let v = i128::from_le_bytes(read_le(row, off));
                match self.layout.types[c] {
                    LogicalType::Decimal { precision, scale } => {
                        ValueView::decimal128(v, precision, scale)
                    }
                    _ => ValueView::int128(v),
                }
            }
            SlotKind::F64 => ValueView::Float64(f64::from_le_bytes(read_le(row, off))),
            SlotKind::VarBytes => {
                let sv = read_sv(row, off);
                let b = if sv.is_inline() {
                    &row[off + 4..off + 4 + sv.len()]
                } else {
                    let hoff = sv.offset().unwrap_or(0) as usize;
                    &self.heap_blocks[sv.buf_idx().unwrap_or(0) as usize][hoff..hoff + sv.len()]
                };
                if matches!(self.layout.types[c], LogicalType::Binary) {
                    ValueView::Binary(b)
                } else {
                    ValueView::Utf8(b)
                }
            }
            SlotKind::VarVariant | SlotKind::VarNested => return None,
        })
    }

    fn eq_valid_col(
        &self,
        row: &[u8],
        id: RowId,
        c: usize,
        col: &ColumnVector<'_>,
        phys: usize,
    ) -> bool {
        if let ColumnData::Dictionary { keys, values } = &col.data {
            return self.eq_valid_col(row, id, c, values, keys.get(phys));
        }
        let (sk, off) = (self.layout.slots[c], self.layout.offsets[c]);
        let var_eq_scalar = |v: VariantRef<'_>, sc: &ScalarValue| {
            matches!((v, sc), (VariantRef::Float64(x), ScalarValue::Float64(y)) if x.is_nan() && y.is_nan())
                || v.cmp_vs_scalar(sc) == Some(Ordering::Equal)
        };
        if sk == SlotKind::VarVariant {
            let va = self.decode_variant_at(row, id, c);
            return col.variant_ref_at(phys).map_or_else(
                || var_eq_scalar(va, &col.slice_row_typed_scalar(phys)),
                |vb| va.cmp_jq_total(&vb) == Ordering::Equal,
            );
        }
        if let Some(vb) = col.variant_ref_at(phys) {
            return var_eq_scalar(vb, &self.read_row_col_scalar(row, id, c));
        }
        let types_fast_compat = match (&self.layout.types[c], &col.logical_type) {
            (LogicalType::Date32, LogicalType::Date32) => true,
            (LogicalType::Date32, _) | (_, LogicalType::Date32) => false,
            (
                LogicalType::Timestamp64 { unit: ua, .. },
                LogicalType::Timestamp64 { unit: ub, .. },
            ) => ua == ub,
            (LogicalType::Timestamp64 { .. }, _) | (_, LogicalType::Timestamp64 { .. }) => false,
            (LogicalType::Decimal { scale: sa, .. }, LogicalType::Decimal { scale: sb, .. }) => {
                sa == sb
            }
            (LogicalType::Decimal { scale: 0, .. }, LogicalType::Int32 | LogicalType::Int64)
            | (LogicalType::Int32 | LogicalType::Int64, LogicalType::Decimal { scale: 0, .. }) => {
                true
            }
            (LogicalType::Decimal { .. }, _) | (_, LogicalType::Decimal { .. }) => false,
            (LogicalType::Utf8, LogicalType::Binary) | (LogicalType::Binary, LogicalType::Utf8) => {
                false
            }
            _ => true,
        };
        if !types_fast_compat {
            if let (Some(lv), Some(rv)) = (self.read_row_col_view(row, c), col.row_view(phys)) {
                return super::eval_ops::cmp_value_views(
                    lv,
                    rv,
                    &SortKey::asc(0),
                    CmpMode::JqTotalOrder,
                ) == Ordering::Equal;
            }
            return super::eval_ops::cmp_scalars(
                &self.read_row_col_scalar(row, id, c),
                &col.slice_row_typed_scalar(phys),
                &SortKey::asc(0),
                CmpMode::JqTotalOrder,
            ) == Ordering::Equal;
        }
        macro_rules! rd {
            ($ty:ty) => {
                <$ty>::from_le_bytes(read_le(row, off))
            };
        }
        match (sk, &col.data) {
            (SlotKind::NullOnly, _) => true,
            (SlotKind::Bool, ColumnData::FlatBool(v)) => (row[off] != 0) == (v[phys] != 0),
            (SlotKind::I32, ColumnData::FlatI32(v)) => rd!(i32) == v[phys],
            (SlotKind::I64, ColumnData::FlatI64(v)) => rd!(i64) == v[phys],
            (SlotKind::U64, ColumnData::FlatU64(v)) => rd!(u64) == v[phys],
            (SlotKind::I128, ColumnData::FlatI128(v)) => rd!(i128) == v[phys],
            (
                SlotKind::I32 | SlotKind::I64 | SlotKind::I128,
                ColumnData::FlatI32(_) | ColumnData::FlatI64(_) | ColumnData::FlatI128(_),
            ) => {
                let lhs = match sk {
                    SlotKind::I32 => i128::from(rd!(i32)),
                    SlotKind::I64 => i128::from(rd!(i64)),
                    _ => rd!(i128),
                };
                let rhs = match &col.data {
                    ColumnData::FlatI32(v) => i128::from(v[phys]),
                    ColumnData::FlatI64(v) => i128::from(v[phys]),
                    ColumnData::FlatI128(v) => v[phys],
                    _ => unreachable!(),
                };
                lhs == rhs
            }
            (SlotKind::F64, ColumnData::FlatF64(v)) => {
                col_hash::f64_to_sortable_u64(rd!(f64)) == col_hash::f64_to_sortable_u64(v[phys])
            }
            (SlotKind::VarBytes, ColumnData::StringView { views, buffers }) => {
                let (stored, cand) = (read_sv(row, off), views[phys]);
                stored.head_u64() == cand.head_u64()
                    && if stored.is_inline() {
                        stored.raw_tail() == cand.raw_tail()
                    } else {
                        self.heap_slice(&stored) == cand.as_bytes(buffers.as_slice())
                    }
            }
            _ => {
                let stored = self.read_row_col_scalar(row, id, c);
                let rhs = match &col.data {
                    ColumnData::Constant { value, .. } => value.clone(),
                    _ => col.slice_row_typed_scalar(phys),
                };
                super::eval_ops::cmp_scalars(&stored, &rhs, &SortKey::asc(0), CmpMode::JqTotalOrder)
                    == Ordering::Equal
            }
        }
    }

    /// Compares two stored rows `a` and `b` on `keys` under `cmp_mode` with zero heap allocations
    /// for primitive, string, and variant keys.
    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) fn cmp_rows(
        &self,
        a: RowId,
        b: RowId,
        keys: &[SortKey],
        cmp_mode: CmpMode,
    ) -> Ordering {
        let (ra, rb) = (self.row_slice(a), self.row_slice(b));
        for k in keys {
            let c = k.col;
            let ord = super::sort::cmp_nulls(
                RowLayout::get_state(ra, c) != 0,
                RowLayout::get_state(rb, c) != 0,
                k,
                cmp_mode,
            )
            .unwrap_or_else(|| {
                let off = self.layout.offsets[c];
                let raw = match self.layout.slots[c] {
                    SlotKind::NullOnly => Ordering::Equal,
                    SlotKind::Bool => ra[off].cmp(&rb[off]),
                    SlotKind::I32 => i32::from_le_bytes(read_le(ra, off))
                        .cmp(&i32::from_le_bytes(read_le(rb, off))),
                    SlotKind::I64 => i64::from_le_bytes(read_le(ra, off))
                        .cmp(&i64::from_le_bytes(read_le(rb, off))),
                    SlotKind::U64 => u64::from_le_bytes(read_le(ra, off))
                        .cmp(&u64::from_le_bytes(read_le(rb, off))),
                    SlotKind::I128 => i128::from_le_bytes(read_le(ra, off))
                        .cmp(&i128::from_le_bytes(read_le(rb, off))),
                    SlotKind::F64 => {
                        let fa = crate::model::columnar::hash::f64_to_sortable_u64(
                            f64::from_le_bytes(read_le(ra, off)),
                        );
                        let fb = crate::model::columnar::hash::f64_to_sortable_u64(
                            f64::from_le_bytes(read_le(rb, off)),
                        );
                        fa.cmp(&fb)
                    }
                    SlotKind::VarBytes => self
                        .heap_slice(&read_sv(ra, off))
                        .cmp(self.heap_slice(&read_sv(rb, off))),
                    SlotKind::VarVariant => self
                        .decode_variant_at(ra, a, c)
                        .cmp_jq_total(&self.decode_variant_at(rb, b, c)),
                    SlotKind::VarNested => {
                        let sa = self.read_nested_scalar(ra, c).unwrap_or(ScalarValue::Null);
                        let sb = self.read_nested_scalar(rb, c).unwrap_or(ScalarValue::Null);
                        super::eval_ops::cmp_scalars(&sa, &sb, &SortKey::asc(0), cmp_mode)
                    }
                };
                if k.descending { raw.reverse() } else { raw }
            });
            if ord != Ordering::Equal {
                return ord;
            }
        }
        Ordering::Equal
    }

    /// Scans stored rows `start..end` for an `I32`/`I64` column `c`, hoisting `SlotKind`,
    /// block stride, and null-absence out of the inner loop.
    #[inline]
    pub(crate) fn scan_i64_col_range(
        &self,
        c: usize,
        start: usize,
        end: usize,
        mut f: impl FnMut(RowId, Option<i64>),
    ) {
        let blocks = &self.blocks;
        let (shift, mask, stride, off) = (
            self.layout.slot_shift,
            self.layout.slot_mask,
            self.layout.stride,
            self.layout.offsets[c],
        );
        let has_nulls = self.col_has_nulls[c];
        let sk = self.layout.slots[c];
        let mut r = start;
        while r < end {
            let blk = &blocks[r >> shift];
            let slot_start = r & mask;
            let count = (self.layout.slots_per_block - slot_start).min(end - r);
            if !has_nulls {
                macro_rules! scan_int {
                    ($ty:ty) => {
                        for k in 0..count {
                            let pos = (slot_start + k) * stride + off;
                            f(
                                RowId((r + k) as u32),
                                Some(i64::from(<$ty>::from_le_bytes(read_le(blk, pos)))),
                            );
                        }
                    };
                }
                match sk {
                    SlotKind::I64 => scan_int!(i64),
                    SlotKind::I32 => scan_int!(i32),
                    _ => {
                        for k in 0..count {
                            f(RowId((r + k) as u32), None);
                        }
                    }
                }
            } else {
                for k in 0..count {
                    let rid = RowId((r + k) as u32);
                    f(rid, self.read_i64_col(rid, c));
                }
            }
            r += count;
        }
    }

    /// Vectorized column-at-a-time gather of `ids` into a dense, budget-tracked [`OwnedBatch`].
    pub(crate) fn gather_to_batch(
        &self,
        ids: &[RowId],
        batch_seq: u64,
        budget: Option<&Arc<dyn BudgetAccount>>,
    ) -> Result<OwnedBatch, EngineError> {
        self.gather_impl(ids, false, batch_seq, budget, |&id| Some(id))
    }

    /// Vectorized column-at-a-time gather of `ids` (where `None` yields a SQL `NULL` row) into a
    /// dense, budget-tracked [`OwnedBatch`].
    pub(crate) fn gather_optional_to_batch(
        &self,
        ids: &[Option<RowId>],
        batch_seq: u64,
        budget: Option<&Arc<dyn BudgetAccount>>,
    ) -> Result<OwnedBatch, EngineError> {
        self.gather_impl(ids, true, batch_seq, budget, |&id| id)
    }

    #[inline(always)]
    fn gather_impl<I: Copy>(
        &self,
        ids: &[I],
        optional: bool,
        batch_seq: u64,
        budget: Option<&Arc<dyn BudgetAccount>>,
        get_id: impl Fn(&I) -> Option<RowId> + Copy,
    ) -> Result<OwnedBatch, EngineError> {
        let n = ids.len();
        let mut batch = VectorBatch::new_with_schema(&self.layout.types, n);
        let blocks = &self.blocks;
        let (shift, mask, stride) = (
            self.layout.slot_shift,
            self.layout.slot_mask,
            self.layout.stride,
        );
        // Fused 2-column fixed non-null gather: 1 cache-line fetch per RowId instead of 2.
        if self.layout.slots.len() == 2 && !self.col_has_nulls[0] && !self.col_has_nulls[1] {
            let (off0, off1) = (self.layout.offsets[0], self.layout.offsets[1]);
            if let [c0, c1] = batch.columns.as_mut_slice() {
                macro_rules! fused2 {
                    ($($s1:ident, $v1:ident, $def1:expr => $t1:ty),+) => {
                        match (self.layout.slots[0], self.layout.slots[1], &mut c0.data, &mut c1.data) {
                            $((SlotKind::I64, SlotKind::$s1, ColumnData::FlatI64(v0), ColumnData::$v1(v1)) => {
                                let mut bm: Option<ValidityBitmap> = None;
                                for (r, item) in ids.iter().enumerate() {
                                    if let Some(id) = get_id(item) {
                                        let b = &blocks[(id.0 as usize) >> shift];
                                        let rbase = ((id.0 as usize) & mask) * stride;
                                        v0.push(i64::from_le_bytes(read_le(b, rbase + off0)));
                                        v1.push(<$t1>::from_le_bytes(read_le(b, rbase + off1)));
                                    } else {
                                        bm.get_or_insert_with(|| ValidityBitmap::all_valid(n))
                                            .set_null(r);
                                        v0.push(0);
                                        v1.push($def1);
                                    }
                                }
                                if optional {
                                    c0.set_validity_and_absent(bm.clone(), None);
                                    c1.set_validity_and_absent(bm, None);
                                }
                                batch.raw_len = n;
                                batch.batch_seq = batch_seq;
                                return Ok(batch);
                            })+
                            _ => {}
                        }
                    };
                }
                fused2!(F64, FlatF64, 0.0 => f64, I64, FlatI64, 0 => i64);
            }
        }
        for (c_idx, &sk) in self.layout.slots.iter().enumerate() {
            let off = self.layout.offsets[c_idx];
            if !self.col_has_nulls[c_idx] {
                macro_rules! gather_fast {
                    ($($sk_pat:ident, $var:ident, $def:expr => |$b:ident, $p:ident| $rd:expr),+) => {
                        match (sk, &mut batch.columns[c_idx].data) {
                            $((SlotKind::$sk_pat, ColumnData::$var(v)) => {
                                let mut bm: Option<ValidityBitmap> = None;
                                for (r, item) in ids.iter().enumerate() {
                                    if let Some(id) = get_id(item) {
                                        let $b = &blocks[(id.0 as usize) >> shift];
                                        let $p = ((id.0 as usize) & mask) * stride + off;
                                        v.push($rd);
                                    } else {
                                        bm.get_or_insert_with(|| ValidityBitmap::all_valid(n))
                                            .set_null(r);
                                        v.push($def);
                                    }
                                }
                                if optional {
                                    batch.columns[c_idx].set_validity_and_absent(bm, None);
                                }
                                continue;
                            })+
                            _ => {}
                        }
                    };
                }
                gather_fast!(
                    I64, FlatI64, 0i64 => |b, p| i64::from_le_bytes(read_le(b, p)),
                    F64, FlatF64, 0.0f64 => |b, p| f64::from_le_bytes(read_le(b, p)),
                    I32, FlatI32, 0i32 => |b, p| i32::from_le_bytes(read_le(b, p)),
                    U64, FlatU64, 0u64 => |b, p| u64::from_le_bytes(read_le(b, p)),
                    I128, FlatI128, 0i128 => |b, p| i128::from_le_bytes(read_le(b, p)),
                    Bool, FlatBool, 0u8 => |b, p| b[p]
                );
            }
            self.gather_col_slow(
                c_idx,
                sk,
                n,
                |r| get_id(&ids[r]),
                &mut batch.columns[c_idx],
                budget,
            )?;
        }
        batch.raw_len = n;
        batch.batch_seq = batch_seq;
        Ok(batch)
    }

    fn gather_col_slow(
        &self,
        c_idx: usize,
        sk: SlotKind,
        n: usize,
        id_at: impl Fn(usize) -> Option<RowId>,
        col: &mut ColumnVector<'static>,
        budget: Option<&Arc<dyn BudgetAccount>>,
    ) -> Result<(), EngineError> {
        let off = self.layout.offsets[c_idx];
        let mut valid: Option<ValidityBitmap> = None;
        let mut absent: Option<Box<ValidityBitmap>> = None;
        let mut arena = Vec::new();
        for r in 0..n {
            let Some(id) = id_at(r) else {
                valid
                    .get_or_insert_with(|| ValidityBitmap::all_valid(n))
                    .set_null(r);
                push_default_slot(&mut col.data);
                continue;
            };
            let row = self.row_slice(id);
            let state = RowLayout::get_state(row, c_idx);
            if state != 0 {
                valid
                    .get_or_insert_with(|| ValidityBitmap::all_valid(n))
                    .set_null(r);
                if state == 2 {
                    absent
                        .get_or_insert_with(|| Box::new(ValidityBitmap::all_null(n)))
                        .set_valid(r);
                }
                push_default_slot(&mut col.data);
                continue;
            }
            macro_rules! push_nums {
                ($($sk_p:ident, $var:ident => $ty:ty),+) => {
                    match (sk, &mut col.data) {
                        $((SlotKind::$sk_p, ColumnData::$var(v)) => v.push(<$ty>::from_le_bytes(read_le(row, off))),)+
                        (SlotKind::NullOnly, ColumnData::Constant { len, .. }) => *len += 1,
                        (SlotKind::Bool, ColumnData::FlatBool(v)) => v.push(row[off]),
                        (SlotKind::VarBytes, ColumnData::StringView { views, buffers }) => {
                            views.push(append_arena_view(
                                self.heap_slice(&read_sv(row, off)),
                                &mut arena,
                                buffers,
                                budget,
                            )?);
                        }
                        (SlotKind::VarVariant, ColumnData::Variant(vc)) => {
                            vc.metadata.push_row_meta(
                                r,
                                self.col_variant_meta[c_idx].meta_for_row(id.0 as usize),
                            );
                            vc.values.push(append_arena_view(
                                self.heap_slice(&read_sv(row, off)),
                                &mut arena,
                                &mut vc.buffers,
                                budget,
                            )?);
                        }
                        (SlotKind::VarNested, dst) => {
                            push_scalar_into_col_data(
                                &self.read_nested_scalar(row, c_idx)?,
                                dst,
                                &mut arena,
                            );
                        }
                        _ => push_default_slot(&mut col.data),
                    }
                };
            }
            push_nums!(I32, FlatI32 => i32, I64, FlatI64 => i64, U64, FlatU64 => u64, I128, FlatI128 => i128, F64, FlatF64 => f64);
        }
        match &mut col.data {
            ColumnData::StringView { buffers, .. } => {
                flush_arena_chunk(&mut arena, buffers, budget)?
            }
            ColumnData::Variant(vc) => flush_arena_chunk(&mut arena, &mut vc.buffers, budget)?,
            _ => {}
        }
        col.set_validity_and_absent(valid, absent);
        Ok(())
    }

    /// Gathers all stored rows in insertion order into an [`OwnedBatch`] and clears the store.
    pub(crate) fn drain_to_batch(
        &mut self,
        batch_seq: u64,
        budget: Option<&Arc<dyn BudgetAccount>>,
    ) -> Result<OwnedBatch, EngineError> {
        let ids: Vec<RowId> = (0..self.len as u32).map(RowId).collect();
        let out = self.gather_to_batch(&ids, batch_seq, budget)?;
        self.clear();
        Ok(out)
    }
}

/// Shared single-FD multiplexed spill writer appending arbitrary segments sequentially into ONE
/// [`SpillFile`] so operators performing many flushes never hit OS `EMFILE` caps.
pub(crate) struct MultiplexedSpillAppender {
    file: Option<Arc<dyn SpillFile>>,
    cursor: u64,
}

impl MultiplexedSpillAppender {
    #[inline]
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            file: None,
            cursor: 0,
        }
    }

    pub(crate) fn append_batches(
        &mut self,
        batches: &[OwnedBatch],
        spill_io: &Arc<dyn SpillIo>,
        spilled_counter: Option<&AtomicU64>,
    ) -> Result<SpillSegment, EngineError> {
        let start = self.cursor;
        let (shared, ()) = self.append_with_writer(spill_io, spilled_counter, |w| {
            for b in batches {
                w.write_batch(b)?;
            }
            Ok(())
        })?;
        Ok(SpillSegment {
            file: shared,
            offset: start,
            len: self.cursor.saturating_sub(start),
        })
    }

    pub(crate) fn append_with_writer<R>(
        &mut self,
        spill_io: &Arc<dyn SpillIo>,
        spilled_counter: Option<&AtomicU64>,
        f: impl FnOnce(&mut SpillBatchWriter) -> Result<R, EngineError>,
    ) -> Result<(Arc<dyn SpillFile>, R), EngineError> {
        let file = match &self.file {
            Some(f) => Arc::clone(f),
            None => {
                let created: Arc<dyn SpillFile> = Arc::from(spill_io.create_file()?);
                self.file = Some(Arc::clone(&created));
                created
            }
        };
        let mut writer = SpillBatchWriter::from_shared(Arc::clone(&file), self.cursor);
        let res = f(&mut writer)?;
        let (shared, end) = writer.finish_shared(spilled_counter)?;
        self.cursor = end;
        Ok((shared, res))
    }
}

/// Reloads all [`OwnedBatch`]es stored in `segments`, charging both tracked backing buffers
/// (`budget_acct`) and untracked column-vector bytes (`reservation`).
pub(crate) fn reload_segments_tracked(
    segments: &[SpillSegment],
    budget_acct: Option<&Arc<dyn BudgetAccount>>,
    reservation: &mut MemoryReservation,
) -> Result<Vec<OwnedBatch>, EngineError> {
    let mut out = Vec::new();
    for seg in segments {
        let mut reader = SpillBatchReader::from_segment(seg)?.with_budget(budget_acct.cloned());
        while let Some(batch) = reader.next_batch_reserved(reservation)? {
            out.push(batch);
        }
    }
    Ok(out)
}

/// Validates that `ColumnData` physical variant matches `LogicalType`.
pub(crate) fn validate_column_type_parity(
    ty: &LogicalType,
    data: &ColumnData<'_>,
) -> Result<(), EngineError> {
    let ok = match (ty, data) {
        (LogicalType::Null, ColumnData::Constant { value, .. }) => value.is_null_or_absent(),
        (LogicalType::Bool, ColumnData::FlatBool(_))
        | (LogicalType::Int32 | LogicalType::Date32, ColumnData::FlatI32(_))
        | (LogicalType::Int64 | LogicalType::Timestamp64 { .. }, ColumnData::FlatI64(_))
        | (LogicalType::UInt64, ColumnData::FlatU64(_))
        | (LogicalType::Float64, ColumnData::FlatF64(_))
        | (LogicalType::Utf8 | LogicalType::Binary, ColumnData::StringView { .. })
        | (LogicalType::Variant, ColumnData::Variant(_))
        | (LogicalType::Decimal { .. }, ColumnData::FlatI128(_)) => true,
        (LogicalType::Decimal { precision, .. }, ColumnData::FlatI32(_)) => *precision <= 9,
        (LogicalType::Decimal { precision, .. }, ColumnData::FlatI64(_)) => *precision <= 18,
        (LogicalType::Dict { value_type, .. }, ColumnData::Dictionary { values, .. }) => {
            &values.logical_type == value_type.as_ref()
        }
        (LogicalType::Struct(spec), ColumnData::Struct { fields, .. }) => {
            spec.len() == fields.len()
                && spec
                    .iter()
                    .zip(fields)
                    .all(|((sn, st), (fnm, fc))| sn == fnm && &fc.logical_type == st)
        }
        (LogicalType::List(elem_ty), ColumnData::List { values, .. }) => {
            &values.logical_type == elem_ty.as_ref()
        }
        (_, ColumnData::Constant { value, .. }) => {
            value.is_null_or_absent()
                || matches!(
                    (ty, value),
                    (LogicalType::Bool, ScalarValue::Bool(_))
                        | (LogicalType::Int32, ScalarValue::Int32(_))
                        | (
                            LogicalType::Date32,
                            ScalarValue::Date32(_) | ScalarValue::Int32(_)
                        )
                        | (LogicalType::Int64, ScalarValue::Int64(_))
                        | (LogicalType::UInt64, ScalarValue::UInt64(_))
                        | (
                            LogicalType::Timestamp64 { .. },
                            ScalarValue::Timestamp64 { .. } | ScalarValue::Int64(_)
                        )
                        | (LogicalType::Float64, ScalarValue::Float64(_))
                        | (
                            LogicalType::Decimal { .. },
                            ScalarValue::Decimal128 { .. }
                                | ScalarValue::Int128(_)
                                | ScalarValue::Int64(_)
                                | ScalarValue::Int32(_)
                        )
                        | (LogicalType::Utf8, ScalarValue::Utf8(_))
                        | (LogicalType::Binary, ScalarValue::Binary(_))
                        | (LogicalType::Variant, ScalarValue::Variant(_))
                        | (LogicalType::Struct(_), ScalarValue::Struct(_))
                        | (LogicalType::List(_), ScalarValue::List(_))
                )
        }
        _ => false,
    };
    if ok {
        Ok(())
    } else {
        Err(EngineError::Io(IoError::InvalidInput))
    }
}

#[cfg(test)]
mod tests;
