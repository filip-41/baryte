//! Columnar batch concatenation, indexed gather, chunk splitting, and scalar materialization.

use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

use crate::host::Executor;
use crate::host::parallel::DisjointBuf;
use crate::model::columnar::{
    BATCH_SIZE, BudgetAccount, ColumnData, ColumnVector, LogicalType, MAX_BUFFER_CHUNK_BYTES,
    OwnedBatch, ScalarValue, StringView, VARIANT_EMPTY_METADATA, ValidityBitmap, VariantColumn,
    VectorBatch, decode_variant_framed, variant_enc,
};

use super::super::budget::logical_type_row_width;
use super::super::row_store::{append_arena_view, flush_arena_chunk};
use super::super::{EngineError, unwrap_dict_type};
use super::col_row_is_null;

/// Invokes `$macro!(FlatI32, FlatI64, FlatU64, FlatI128, FlatF64, FlatBool)`.
macro_rules! with_flat_fixed {
    ($cb:ident) => {
        $cb!(FlatI32, FlatI64, FlatU64, FlatI128, FlatF64, FlatBool)
    };
}

/// Flushes any buffered out-of-line string/variant arena bytes onto `data`'s own backing buffers.
#[inline]
pub(crate) fn flush_col_arena(
    data: &mut ColumnData<'static>,
    str_arena: &mut Vec<u8>,
    budget: Option<&Arc<dyn BudgetAccount>>,
) -> Result<(), EngineError> {
    if str_arena.is_empty() {
        return Ok(());
    }
    match data {
        ColumnData::StringView { buffers, .. } => flush_arena_chunk(str_arena, buffers, budget),
        ColumnData::Variant(vc) => flush_arena_chunk(str_arena, &mut vc.buffers, budget),
        _ => {
            str_arena.clear();
            Ok(())
        }
    }
}

fn parallel_copy_flat<T: Copy + Default + Send + Sync>(
    batches: &[VectorBatch<'_>],
    offsets: &[usize],
    total_rows: usize,
    workers: usize,
    exec: &dyn Executor,
    extract: impl for<'a> Fn(&'a ColumnVector<'_>) -> &'a [T] + Sync,
    col_idx: usize,
) -> Vec<T> {
    let mut dst = vec![T::default(); total_rows];
    let view = DisjointBuf::from_slice(&mut dst);
    let next_b = AtomicUsize::new(0);
    exec.run_parallel(workers, &|_wid, _active| loop {
        let b_start = next_b.fetch_add(16, AtomicOrdering::Relaxed);
        if b_start >= batches.len() {
            break;
        }
        for bi in b_start..(b_start + 16).min(batches.len()) {
            let b = &batches[bi];
            if b.raw_len == 0 {
                continue;
            }
            let src = extract(&b.columns[col_idx]);
            // SAFETY: Batch offsets are strictly disjoint across all `bi`.
            unsafe { view.slice_mut(offsets[bi], b.raw_len) }.copy_from_slice(&src[..b.raw_len]);
        }
    });
    dst
}

/// Parallel concatenation of dense flat non-null fixed-width [`VectorBatch`]es into a single
/// [`OwnedBatch`], falling back to [`concat_to_owned_batch`] when selection vectors, nulls, or
/// variable-width columns are present.
pub(crate) fn concat_to_owned_batch_parallel(
    batches: &[VectorBatch<'_>],
    schema: &[LogicalType],
    exec: &dyn Executor,
) -> OwnedBatch {
    let total_rows: usize = batches.iter().map(VectorBatch::len).sum();
    let can_parallel = total_rows >= 65_536
        && exec.parallelism() > 1
        && batches.len() > 1
        && batches[0].columns.len() == schema.len()
        && batches.iter().all(|b| {
            b.sel.is_none()
                && b.columns.len() == schema.len()
                && b.columns.iter().zip(&batches[0].columns).all(|(c, f)| {
                    c.is_fast_all_valid()
                        && core::mem::discriminant(&c.data) == core::mem::discriminant(&f.data)
                        && c.is_flat_fixed()
                })
        });
    if !can_parallel {
        return concat_to_owned_batch(batches, schema);
    }

    let mut cur = 0usize;
    let offsets: Vec<usize> = batches
        .iter()
        .map(|b| {
            let o = cur;
            cur += b.raw_len;
            o
        })
        .collect();
    let workers = exec.parallelism().min(batches.len()).max(1);
    let columns = schema
        .iter()
        .enumerate()
        .map(|(c_idx, ty)| {
            macro_rules! par_copy {
                ($($var:ident),+) => {
                    match &batches[0].columns[c_idx].data {
                        $(ColumnData::$var(_) => ColumnData::$var(parallel_copy_flat(
                            batches,
                            &offsets,
                            total_rows,
                            workers,
                            exec,
                            |c| match &c.data {
                                ColumnData::$var(s) => s,
                                _ => unreachable!(),
                            },
                            c_idx,
                        )),)+
                        _ => unreachable!(),
                    }
                };
            }
            ColumnVector::new(ty.clone(), with_flat_fixed!(par_copy))
        })
        .collect();

    VectorBatch::dense(columns, total_rows, 0)
}

/// Concatenates an arbitrary slice of [`VectorBatch`]es into a single dense [`OwnedBatch`].
pub(crate) fn concat_to_owned_batch(
    batches: &[VectorBatch<'_>],
    schema: &[LogicalType],
) -> OwnedBatch {
    let total_rows: usize = batches.iter().map(VectorBatch::len).sum();
    let flat_schema: Vec<LogicalType> = schema.iter().map(unwrap_dict_type).collect();
    let mut out = VectorBatch::new_with_schema(&flat_schema, total_rows);
    if total_rows == 0 {
        return out;
    }

    for (c_idx, dst_col) in out.columns.iter_mut().enumerate() {
        let mut dst_valid: Option<ValidityBitmap> = None;
        let mut dst_absent: Option<Box<ValidityBitmap>> = None;
        let mut row_cursor = 0usize;
        let mut str_arena = Vec::new();
        for batch in batches {
            let blen = batch.len();
            if blen == 0 {
                continue;
            }
            if let Some(sel) = batch.sel.as_deref() {
                let _ = append_indexed_col_rows(
                    &batch.columns[c_idx],
                    sel,
                    row_cursor,
                    &mut dst_col.data,
                    &mut dst_valid,
                    &mut dst_absent,
                    &mut str_arena,
                );
            } else {
                append_dense_col_rows(
                    &batch.columns[c_idx],
                    batch.raw_len,
                    dst_col,
                    &mut dst_valid,
                    &mut dst_absent,
                    row_cursor,
                    &mut str_arena,
                );
            }
            row_cursor += blen;
        }
        let _ = flush_col_arena(&mut dst_col.data, &mut str_arena, None);
        dst_col.set_validity_and_absent(dst_valid, dst_absent);
    }
    out.raw_len = total_rows;
    out
}

#[inline]
pub(crate) fn record_null_absent(
    src: &ColumnVector<'_>,
    phys: usize,
    dst_row: usize,
    total_len: usize,
    dst_valid: &mut Option<ValidityBitmap>,
    dst_absent: &mut Option<Box<ValidityBitmap>>,
) {
    let bm = dst_valid.get_or_insert_with(|| ValidityBitmap::all_valid(total_len));
    while bm.len() < total_len {
        bm.push(true);
    }
    bm.set_null(dst_row);
    if src.is_absent(phys) {
        let ab = dst_absent.get_or_insert_with(|| Box::new(ValidityBitmap::all_null(total_len)));
        while ab.len() < total_len {
            ab.push(false);
        }
        ab.set_valid(dst_row);
    }
}

#[inline]
fn extend_validity_len(
    dst_valid: &mut Option<ValidityBitmap>,
    dst_absent: &mut Option<Box<ValidityBitmap>>,
    target_len: usize,
) {
    if let Some(bm) = dst_valid.as_mut() {
        while bm.len() < target_len {
            bm.push(true);
        }
    }
    if let Some(ab) = dst_absent.as_mut() {
        while ab.len() < target_len {
            ab.push(false);
        }
    }
}

fn append_dense_col_rows(
    src: &ColumnVector<'_>,
    raw_len: usize,
    dst: &mut ColumnVector<'static>,
    dst_valid: &mut Option<ValidityBitmap>,
    dst_absent: &mut Option<Box<ValidityBitmap>>,
    row_offset: usize,
    str_arena: &mut Vec<u8>,
) {
    let target_len = row_offset + raw_len;
    extend_validity_len(dst_valid, dst_absent, target_len);

    if src.is_fast_all_valid() {
        macro_rules! extend_flat {
            ($($var:ident),+) => {
                match (&src.data, &mut dst.data) {
                    $((ColumnData::$var(s), ColumnData::$var(d)) => {
                        d.extend_from_slice(&s[..raw_len]);
                        return;
                    })+
                    _ => {}
                }
            };
        }
        with_flat_fixed!(extend_flat);
    }

    for i in 0..raw_len {
        if col_row_is_null(src, i) {
            record_null_absent(src, i, row_offset + i, target_len, dst_valid, dst_absent);
            push_default_slot(&mut dst.data);
        } else {
            copy_non_null_row(src, i, &mut dst.data, str_arena);
        }
    }
}

#[inline]
pub(crate) fn push_default_slot(data: &mut ColumnData<'_>) {
    macro_rules! push_zero {
        ($($var:ident),+) => {
            match data {
                $(ColumnData::$var(v) => v.push(Default::default()),)+
                ColumnData::StringView { views, .. } => views.push(StringView::EMPTY),
                ColumnData::Constant { len, .. } => *len += 1,
                ColumnData::Dictionary { keys, .. } => keys.push(0),
                ColumnData::Variant(vc) => {
                    let idx = vc.values.len();
                    vc.metadata.push_row_meta(idx, &VARIANT_EMPTY_METADATA);
                    vc.values.push(VariantColumn::null_view());
                }
                ColumnData::Struct { fields, len } => {
                    for (_, fc) in fields.iter_mut() {
                        push_default_slot(&mut fc.data);
                        fc.push_valid_row();
                    }
                    *len += 1;
                }
                ColumnData::List { offsets, .. } => {
                    let last = offsets.last().copied().unwrap_or(0);
                    if offsets.is_empty() {
                        offsets.push(0);
                    }
                    offsets.push(last);
                }
            }
        };
    }
    with_flat_fixed!(push_zero);
}

#[inline]
pub(crate) fn copy_non_null_row_checked(
    src: &ColumnVector<'_>,
    phys: usize,
    dst: &mut ColumnData<'static>,
    str_arena: &mut Vec<u8>,
) -> Result<usize, EngineError> {
    macro_rules! push_flat {
        ($($var:ident),+) => {
            match (&src.data, dst) {
                $((ColumnData::$var(s), ColumnData::$var(d)) => { d.push(s[phys]); Ok(0) })+
                (
                    ColumnData::StringView { views: s, buffers: sb },
                    ColumnData::StringView { views: d, buffers: db },
                ) => {
                    let sv = s[phys];
                    if sv.is_inline() {
                        d.push(sv);
                        Ok(0)
                    } else {
                        let b = sv.as_bytes(sb.as_slice());
                        d.push(append_arena_view(b, str_arena, db, None)?);
                        Ok(b.len())
                    }
                }
                (ColumnData::Variant(s), ColumnData::Variant(d)) => {
                    let raw = s.raw_value(phys);
                    d.metadata.push_row_meta(d.values.len(), s.meta_for_row(phys));
                    d.values.push(append_arena_view(raw, str_arena, &mut d.buffers, None)?);
                    Ok(raw.len())
                }
                (ColumnData::Dictionary { keys, values }, dst_data) => {
                    copy_non_null_row_checked(values, keys.get(phys), dst_data, str_arena)
                }
                (ColumnData::Constant { value, .. }, dst_data) => {
                    let before = str_arena.len();
                    push_scalar_into_col_data(value, dst_data, str_arena);
                    Ok(str_arena.len().saturating_sub(before))
                }
                (_, dst_data) => {
                    let before = str_arena.len();
                    let scalar = src.slice_row_typed_scalar(phys);
                    push_scalar_into_col_data(&scalar, dst_data, str_arena);
                    Ok(str_arena.len().saturating_sub(before))
                }
            }
        };
    }
    with_flat_fixed!(push_flat)
}

#[inline]
pub(crate) fn copy_non_null_row(
    src: &ColumnVector<'_>,
    phys: usize,
    dst: &mut ColumnData<'static>,
    str_arena: &mut Vec<u8>,
) {
    let _ = copy_non_null_row_checked(src, phys, dst, str_arena);
}

#[inline]
pub(crate) fn push_scalar_into_col_data(
    val: &ScalarValue,
    dst: &mut ColumnData<'static>,
    str_arena: &mut Vec<u8>,
) {
    let _ = push_scalar_into_col_data_budgeted(val, dst, str_arena, None);
}

#[inline]
fn push_scalar_into_col_data_budgeted(
    val: &ScalarValue,
    dst: &mut ColumnData<'static>,
    str_arena: &mut Vec<u8>,
    budget: Option<&Arc<dyn BudgetAccount>>,
) -> Result<(), EngineError> {
    match (val, dst) {
        (ScalarValue::Int32(x) | ScalarValue::Date32(x), ColumnData::FlatI32(d)) => d.push(*x),
        (ScalarValue::Decimal128 { value, .. }, ColumnData::FlatI32(d)) => d.push(*value as i32),
        (
            ScalarValue::Int64(x) | ScalarValue::Timestamp64 { ticks: x, .. },
            ColumnData::FlatI64(d),
        ) => d.push(*x),
        (ScalarValue::UInt64(x), ColumnData::FlatU64(d)) => d.push(*x),
        (ScalarValue::Decimal128 { value, .. }, ColumnData::FlatI64(d)) => d.push(*value as i64),
        (
            ScalarValue::Int128(x) | ScalarValue::Decimal128 { value: x, .. },
            ColumnData::FlatI128(d),
        ) => d.push(*x),
        (ScalarValue::Float64(x), ColumnData::FlatF64(d)) => d.push(*x),
        (ScalarValue::Bool(x), ColumnData::FlatBool(d)) => d.push(u8::from(*x)),
        (ScalarValue::Utf8(s), ColumnData::StringView { views, buffers }) => {
            views.push(append_arena_view(s.as_bytes(), str_arena, buffers, budget)?);
        }
        (ScalarValue::Binary(b), ColumnData::StringView { views, buffers }) => {
            views.push(append_arena_view(b, str_arena, buffers, budget)?);
        }
        (ScalarValue::Variant(framed), ColumnData::Variant(d)) => {
            let (meta, raw) =
                decode_variant_framed(framed).unwrap_or((&VARIANT_EMPTY_METADATA[..], &[]));
            d.metadata.push_row_meta(d.values.len(), meta);
            d.values
                .push(append_arena_view(raw, str_arena, &mut d.buffers, budget)?);
        }
        (val, ColumnData::Variant(d)) => {
            let mut tmp = Vec::with_capacity(16);
            variant_enc::encode_scalar(&mut tmp, val);
            d.metadata
                .push_row_meta(d.values.len(), &VARIANT_EMPTY_METADATA);
            d.values
                .push(append_arena_view(&tmp, str_arena, &mut d.buffers, budget)?);
        }
        (ScalarValue::Struct(vals), ColumnData::Struct { fields, len }) => {
            let row = *len;
            for (fi, (_, fc)) in fields.iter_mut().enumerate() {
                let mut child_arena = Vec::new();
                push_child_scalar(
                    vals.get(fi).map_or(&ScalarValue::Null, |(_, sv)| sv),
                    fc,
                    row,
                    &mut child_arena,
                    budget,
                )?;
                flush_col_arena(&mut fc.data, &mut child_arena, budget)?;
            }
            *len += 1;
        }
        (ScalarValue::List(items), ColumnData::List { offsets, values }) => {
            if offsets.is_empty() {
                offsets.push(0);
            }
            let mut child_arena = Vec::new();
            for item in items {
                let idx = values.len();
                push_child_scalar(item, values, idx, &mut child_arena, budget)?;
            }
            flush_col_arena(&mut values.data, &mut child_arena, budget)?;
            offsets.push(values.len() as u32);
        }
        (_, dst_data) => push_default_slot(dst_data),
    }
    Ok(())
}

#[inline]
fn push_child_scalar(
    val: &ScalarValue,
    col: &mut ColumnVector<'static>,
    row: usize,
    arena: &mut Vec<u8>,
    budget: Option<&Arc<dyn BudgetAccount>>,
) -> Result<(), EngineError> {
    if val.is_null_or_absent() {
        push_default_slot(&mut col.data);
        if val.is_absent() {
            col.set_absent(row);
        } else {
            col.set_null(row);
        }
        Ok(())
    } else {
        push_scalar_into_col_data_budgeted(val, &mut col.data, arena, budget)?;
        col.push_valid_row();
        Ok(())
    }
}

#[inline]
fn slice_bitmap_aligned(
    bm: &ValidityBitmap,
    lo: usize,
    hi: usize,
    trivial_word: u64,
) -> Option<ValidityBitmap> {
    debug_assert_eq!(lo & 63, 0);
    let len = hi - lo;
    let slice = &bm.words()[lo >> 6..hi.div_ceil(64)];
    let rem = len & 63;
    let last_mask = if rem == 0 {
        u64::MAX
    } else {
        (1u64 << rem) - 1
    };
    let trivial = slice[..slice.len() - 1].iter().all(|&w| w == trivial_word)
        && (slice[slice.len() - 1] & last_mask) == (trivial_word & last_mask);
    (!trivial).then(|| ValidityBitmap::from_words(slice.to_vec(), len))
}

#[inline]
fn slice_col_aligned(col: &ColumnVector<'static>, lo: usize, hi: usize) -> ColumnVector<'static> {
    macro_rules! slice_flat {
        ($($var:ident),+) => {
            match &col.data {
                $(ColumnData::$var(v) => ColumnData::$var(v[lo..hi].to_vec()),)+
                ColumnData::StringView { views, buffers } => ColumnData::StringView {
                    views: views[lo..hi].to_vec(),
                    buffers: buffers.clone(),
                },
                _ => unreachable!(),
            }
        };
    }
    let data = with_flat_fixed!(slice_flat);
    let val = col
        .validity()
        .and_then(|bm| slice_bitmap_aligned(bm, lo, hi, u64::MAX));
    let abs = col
        .absent()
        .and_then(|bm| slice_bitmap_aligned(bm, lo, hi, 0))
        .map(Box::new);
    ColumnVector::with_validity_and_absent(col.logical_type.clone(), data, val, abs)
}

/// Splits a dense [`OwnedBatch`] into standard [`BATCH_SIZE`] chunks using fast contiguous slice
/// copies for flat fixed-width and zero-copy `StringView` columns, draining column-by-column so
/// each source buffer is freed immediately after chunking.
pub(crate) fn split_dense_owned_batch(batch: OwnedBatch) -> Vec<OwnedBatch> {
    let n = batch.len();
    if n == 0 {
        return Vec::new();
    }
    if n <= BATCH_SIZE {
        return vec![batch];
    }

    let all_sliceable = batch.sel.is_none()
        && batch.columns.iter().all(|c| {
            (c.is_flat_fixed() || matches!(c.data, ColumnData::StringView { .. }))
                && c.validity().is_none_or(|bm| bm.len() >= n)
                && c.absent().is_none_or(|bm| bm.len() >= n)
        });
    if all_sliceable {
        let num_chunks = n.div_ceil(BATCH_SIZE);
        let num_cols = batch.columns.len();
        let mut out_batches: Vec<OwnedBatch> = (0..num_chunks)
            .map(|seq| {
                let lo = seq * BATCH_SIZE;
                VectorBatch::dense(
                    Vec::with_capacity(num_cols),
                    (lo + BATCH_SIZE).min(n) - lo,
                    seq as u64,
                )
            })
            .collect();
        for col in batch.columns {
            for (seq, dst) in out_batches.iter_mut().enumerate() {
                let lo = seq * BATCH_SIZE;
                let hi = (lo + BATCH_SIZE).min(n);
                dst.columns.push(slice_col_aligned(&col, lo, hi));
            }
            drop(col);
        }
        return out_batches;
    }

    let indices: Vec<u32> = (0..n as u32).collect();
    gather_to_owned_batches(&batch, &indices)
}

/// Gathers `indices` from a dense `batch` into chunked [`OwnedBatch`]es of at most [`BATCH_SIZE`]
/// rows each.
pub(crate) fn gather_to_owned_batches(batch: &VectorBatch<'_>, indices: &[u32]) -> Vec<OwnedBatch> {
    gather_to_owned_batches_chunked(batch, indices, BATCH_SIZE)
}

/// Computes a spill run chunk row count sized so `fanin` concurrent merge cursors fit inside
/// `limit` bytes without starving or triggering spurious `OutOfMemory`.
#[inline]
pub(crate) fn spill_chunk_rows_for_budget(schema: &[LogicalType], limit: usize) -> usize {
    let row_w: usize = schema
        .iter()
        .map(logical_type_row_width)
        .fold(0usize, usize::saturating_add)
        .max(8);
    (limit / row_w.saturating_mul(24).max(256)).clamp(1, BATCH_SIZE)
}

/// Appends rows indexed by `phys_rows` from `src` into `(dst_data, dst_valid, dst_absent, dst_arena)`
/// starting at logical row `start_len`, returning newly appended out-of-line arena bytes.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn append_indexed_col_rows(
    src: &ColumnVector<'_>,
    phys_rows: &[u32],
    start_len: usize,
    dst_data: &mut ColumnData<'static>,
    dst_valid: &mut Option<ValidityBitmap>,
    dst_absent: &mut Option<Box<ValidityBitmap>>,
    dst_arena: &mut Vec<u8>,
) -> Result<usize, EngineError> {
    let new_len = start_len + phys_rows.len();
    if src.is_fast_all_valid()
        && src.absent().is_none()
        && dst_valid.is_none()
        && dst_absent.is_none()
    {
        macro_rules! fast_gather {
            ($($var:ident),+) => {
                match (&src.data, &mut *dst_data) {
                    $((ColumnData::$var(s), ColumnData::$var(d)) => {
                        for &r in phys_rows { d.push(s[r as usize]); }
                        return Ok(0);
                    })+
                    (
                        ColumnData::StringView { views: s, buffers: sb },
                        ColumnData::StringView { views: d, buffers: db },
                    ) => {
                        let sb_slice = sb.as_slice();
                        let mut total_outline = 0usize;
                        for &r in phys_rows {
                            let sv = s[r as usize];
                            if !sv.is_inline() {
                                total_outline = total_outline.saturating_add(sv.len());
                            }
                        }
                        if total_outline == 0 {
                            for &r in phys_rows {
                                d.push(s[r as usize]);
                            }
                            return Ok(0);
                        }
                        if !dst_arena.is_empty()
                            && dst_arena.len().saturating_add(total_outline)
                                > MAX_BUFFER_CHUNK_BYTES
                        {
                            flush_arena_chunk(dst_arena, db, None)?;
                        }
                        if dst_arena.len().saturating_add(total_outline) <= MAX_BUFFER_CHUNK_BYTES
                            && let Ok(buf_idx) = u32::try_from(db.len())
                            && buf_idx <= i32::MAX as u32
                        {
                            let base_off = dst_arena.len();
                            let need = base_off + total_outline;
                            if dst_arena.capacity() < need {
                                let target = need.next_power_of_two().max(4096);
                                dst_arena.reserve_exact(target - base_off);
                            }
                            let single_buf =
                                (sb_slice.len() == 1).then(|| sb_slice[0].as_slice());
                            let mut cur_off = base_off;
                            let dst_base = dst_arena.as_mut_ptr();
                            for &r in phys_rows {
                                let sv = s[r as usize];
                                if sv.is_inline() {
                                    d.push(sv);
                                    continue;
                                }
                                let off = sv.offset().unwrap_or(0) as usize;
                                let buf = match single_buf {
                                    Some(b0) => b0,
                                    None => sb_slice[sv.buf_idx().unwrap_or(0) as usize].as_slice(),
                                };
                                let bytes = &buf[off..off + sv.len()];
                                let len = bytes.len();
                                let src_ptr = bytes.as_ptr();
                                // SAFETY: `dst_arena` has capacity >= `base_off + total_outline`,
                                // `cur_off + len <= need <= capacity`, `src_ptr` and `dst_base` do
                                // not alias, and every outline `StringView` satisfies `len > 12`.
                                unsafe {
                                    let dst_ptr = dst_base.add(cur_off);
                                    if len <= 16 {
                                        core::ptr::copy_nonoverlapping(src_ptr, dst_ptr, 8);
                                        core::ptr::copy_nonoverlapping(
                                            src_ptr.add(len - 8),
                                            dst_ptr.add(len - 8),
                                            8,
                                        );
                                    } else if len <= 32 {
                                        core::ptr::copy_nonoverlapping(src_ptr, dst_ptr, 16);
                                        core::ptr::copy_nonoverlapping(
                                            src_ptr.add(len - 16),
                                            dst_ptr.add(len - 16),
                                            16,
                                        );
                                    } else {
                                        core::ptr::copy_nonoverlapping(src_ptr, dst_ptr, len);
                                    }
                                }
                                d.push(sv.with_loc(buf_idx, cur_off as u32));
                                cur_off += len;
                            }
                            // SAFETY: Initialized `base_off..cur_off` within reserved capacity.
                            unsafe { dst_arena.set_len(cur_off) };
                            return Ok(total_outline);
                        }
                    }
                    _ => {}
                }
            };
        }
        with_flat_fixed!(fast_gather);
    }
    extend_validity_len(dst_valid, dst_absent, new_len);
    let mut arena_added = 0usize;
    for (offset, &r) in phys_rows.iter().enumerate() {
        let phys = r as usize;
        if col_row_is_null(src, phys) {
            record_null_absent(
                src,
                phys,
                start_len + offset,
                new_len,
                dst_valid,
                dst_absent,
            );
            push_default_slot(dst_data);
        } else {
            arena_added = arena_added
                .saturating_add(copy_non_null_row_checked(src, phys, dst_data, dst_arena)?);
        }
    }
    Ok(arena_added)
}

/// Gathers `rows` (`<= BATCH_SIZE`) from `batch` into a dense [`OwnedBatch`], using fast contiguous
/// slice copies when `is_identity` is set on flat non-null columns.
#[inline]
pub(crate) fn gather_to_owned_batch_ex(
    batch: &VectorBatch<'_>,
    rows: &[u32],
    is_identity: bool,
) -> OwnedBatch {
    let n = rows.len();
    let mut columns = Vec::with_capacity(batch.columns.len());
    for col in &batch.columns {
        if is_identity && col.is_fast_all_valid() && col.absent().is_none() {
            macro_rules! copy_flat {
                ($($var:ident),+) => {
                    match &col.data {
                        $(ColumnData::$var(s) => {
                            let mut v = Vec::with_capacity(n);
                            v.extend_from_slice(&s[..n]);
                            columns.push(ColumnVector::new(col.logical_type.clone(), ColumnData::$var(v)));
                            continue;
                        })+
                        _ => {}
                    }
                };
            }
            with_flat_fixed!(copy_flat);
        }
        let mut dst = ColumnVector::new_empty(col.logical_type.clone(), n);
        let (mut bm, mut ab, mut arena) = (None, None, Vec::new());
        let _ = append_indexed_col_rows(col, rows, 0, &mut dst.data, &mut bm, &mut ab, &mut arena);
        let _ = flush_col_arena(&mut dst.data, &mut arena, None);
        dst.set_validity_and_absent(bm, ab);
        columns.push(dst);
    }
    VectorBatch::dense(columns, n, 0)
}

pub(crate) fn gather_to_owned_batches_chunked(
    batch: &VectorBatch<'_>,
    indices: &[u32],
    chunk_rows: usize,
) -> Vec<OwnedBatch> {
    if indices.is_empty() {
        return Vec::new();
    }
    let chunk_rows = chunk_rows.clamp(1, BATCH_SIZE);
    indices
        .chunks(chunk_rows)
        .enumerate()
        .map(|(seq, chunk)| {
            let mut out = gather_to_owned_batch_ex(batch, chunk, false);
            out.batch_seq = seq as u64;
            out
        })
        .collect()
}

/// Converts a slice of scalar rows into a dense [`OwnedBatch`], splitting per-column string/variant
/// arenas cleanly below `i32::MAX` offsets and optionally tracking newly allocated buffers against
/// `budget`.
pub(crate) fn scalars_rows_to_owned_batch_with_budget<R: AsRef<[ScalarValue]>>(
    rows: &[R],
    schema: &[LogicalType],
    batch_seq: u64,
    budget: Option<&Arc<dyn BudgetAccount>>,
) -> Result<OwnedBatch, EngineError> {
    let n = rows.len();
    let mut batch = VectorBatch::new_with_schema(schema, n);
    batch.batch_seq = batch_seq;
    if n == 0 {
        return Ok(batch);
    }
    for (c_idx, col) in batch.columns.iter_mut().enumerate() {
        let (mut bm, mut ab, mut str_arena) = (None, None, Vec::new());
        for (r, row_ref) in rows.iter().enumerate() {
            let val = row_ref.as_ref().get(c_idx).unwrap_or(&ScalarValue::Null);
            if val.is_null_or_absent() {
                bm.get_or_insert_with(|| ValidityBitmap::all_valid(n))
                    .set_null(r);
                if val.is_absent() {
                    ab.get_or_insert_with(|| Box::new(ValidityBitmap::all_null(n)))
                        .set_valid(r);
                }
                push_default_slot(&mut col.data);
            } else {
                push_scalar_into_col_data_budgeted(val, &mut col.data, &mut str_arena, budget)?;
            }
        }
        flush_col_arena(&mut col.data, &mut str_arena, budget)?;
        col.set_validity_and_absent(bm, ab);
    }
    batch.raw_len = n;
    Ok(batch)
}
