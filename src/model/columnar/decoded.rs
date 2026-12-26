//! Non-invasive zero-copy [`DecodedSlice`] adapter over [`ColumnVector`] preserving native
//! physical widths (`I32`, `I64`, `U64`, `I128`, `F64`, `FlatBool`, `StringView`), native
//! `DictKeys` (`U16` and `U32`), BOTH `validity` and `absent` bitmaps (`Sq4vl`), and shared
//! branchless 64-lane selection compaction kernels.

#![allow(dead_code)]

use alloc::borrow::Cow;
#[allow(unused_imports)]
use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use crate::model::value_view::ValueView;

use super::{
    BufferBacking, CmpOp, ColumnData, ColumnVector, DictKeys, LogicalType, ScalarValue, StringView,
    ValidityBitmap, VariantColumn, VariantRef,
};

/// Native physical slice borrowed from a [`ColumnVector`] without width widening.
#[derive(Clone, Copy)]
pub(crate) enum PhysData<'a> {
    /// Contiguous `i32` array (`Int32`, `Date32`, `Decimal(p <= 9)`).
    I32(&'a [i32]),
    /// Contiguous `i64` array (`Int64`, `Timestamp64`, `Decimal(p <= 18)`).
    I64(&'a [i64]),
    /// Contiguous `u64` array (`UInt64`).
    U64(&'a [u64]),
    /// Contiguous `i128` array (`Decimal(p <= 38)`).
    I128(&'a [i128]),
    /// Contiguous IEEE-754 `f64` array (`Float64`).
    F64(&'a [f64]),
    /// Contiguous 1-byte-per-row boolean array (`0` = false, `1` = true).
    Bool(&'a [u8]),
    /// Contiguous 16-byte Arrow `StringView` array plus borrowed buffer slice.
    StringView {
        /// Per-row relocatable 16-byte views.
        views: &'a [StringView],
        /// Borrowed backing buffers.
        buffers: &'a [BufferBacking<'a>],
    },
    /// Single repeated scalar constant.
    Constant(&'a ScalarValue),
    /// Borrowed Parquet VARIANT v1 column.
    Variant(&'a VariantColumn<'a>),
    /// Nested `Struct` or `List` column.
    Nested,
}

/// Logical-row to physical-slot indirection map preserving native `u16` and `u32` dict keys.
#[derive(Clone, Copy)]
pub(crate) enum EncodingMap<'a> {
    /// Direct 1:1 row indexing (`phys = row`).
    Flat,
    /// Constant broadcast (`phys = 0`).
    Const,
    /// Native 16-bit dictionary keys (`phys = keys[row] as usize`).
    IndexedU16(&'a [u16]),
    /// Native 32-bit dictionary keys (`phys = keys[row] as usize`).
    IndexedU32(&'a [u32]),
}

impl EncodingMap<'_> {
    /// Maps logical `row` to its physical slot index.
    #[inline(always)]
    #[must_use]
    pub(crate) fn map_row(self, row: usize) -> usize {
        match self {
            Self::Flat => row,
            Self::Const => 0,
            Self::IndexedU16(k) => k[row] as usize,
            Self::IndexedU32(k) => k[row] as usize,
        }
    }

    /// Returns `true` when rows are stored contiguously with 1:1 indexing.
    #[inline(always)]
    #[must_use]
    pub(crate) const fn is_flat(self) -> bool {
        matches!(self, Self::Flat)
    }
}

/// Zero-copy decoded view over any [`ColumnVector`] keeping native widths, `U16`/`U32` dict keys,
/// and BOTH `validity` and `absent` bitmaps.
#[derive(Clone, Copy)]
pub(crate) struct DecodedSlice<'a> {
    /// Unwrapped base [`LogicalType`].
    pub logical_type: &'a LogicalType,
    /// Borrowed native physical payload.
    pub data: PhysData<'a>,
    /// Row-to-slot encoding map.
    pub encoding: EncodingMap<'a>,
    /// Outer Arrow validity bitmap (`None` = all valid unless constant null/absent).
    pub validity: Option<&'a ValidityBitmap>,
    /// Optional `Sq4vl` absence bitmap (`1` = absent).
    pub absent: Option<&'a ValidityBitmap>,
    /// Logical row count.
    #[allow(dead_code)]
    pub len: usize,
}

macro_rules! impl_as_num_cow {
    ($name:ident, $ty:ty, $phys:ident, $zero:expr) => {
        /// Borrows flat storage zero-copy or materializes/widens numeric values into `Vec`.
        #[inline(never)]
        #[must_use]
        pub(crate) fn $name(self, len: usize) -> Cow<'a, [$ty]> {
            if self.encoding.is_flat()
                && let PhysData::$phys(v) = self.data
            {
                return Cow::Borrowed(v);
            }
            let enc = self.encoding;
            let out = match self.data {
                PhysData::I32(v) => (0..len).map(|i| v[enc.map_row(i)] as $ty).collect(),
                PhysData::I64(v) => (0..len).map(|i| v[enc.map_row(i)] as $ty).collect(),
                PhysData::U64(v) => (0..len).map(|i| v[enc.map_row(i)] as $ty).collect(),
                PhysData::I128(v) => (0..len).map(|i| v[enc.map_row(i)] as $ty).collect(),
                PhysData::F64(v) => (0..len).map(|i| v[enc.map_row(i)] as $ty).collect(),
                PhysData::Constant(val) => {
                    let c = match *val {
                        ScalarValue::Int32(x) | ScalarValue::Date32(x) => x as $ty,
                        ScalarValue::Int64(x) | ScalarValue::Timestamp64 { ticks: x, .. } => {
                            x as $ty
                        }
                        ScalarValue::UInt64(x) => x as $ty,
                        ScalarValue::Int128(x) | ScalarValue::Decimal128 { value: x, .. } => {
                            x as $ty
                        }
                        ScalarValue::Float64(x) => x as $ty,
                        _ => $zero,
                    };
                    vec![c; len]
                }
                _ => vec![$zero; len],
            };
            Cow::Owned(out)
        }
    };
}

impl<'a> DecodedSlice<'a> {
    /// Borrows `col` as a zero-copy [`DecodedSlice`], unwrapping `Dictionary` indirection in O(1).
    #[inline]
    #[must_use]
    pub(crate) fn decode(col: &'a ColumnVector<'a>) -> Self {
        let (encoding, inner): (EncodingMap<'a>, &'a ColumnVector<'a>) = match &col.data {
            ColumnData::Dictionary { keys, values } => match keys {
                DictKeys::U16(k) => (EncodingMap::IndexedU16(k), values.as_ref()),
                DictKeys::U32(k) => (EncodingMap::IndexedU32(k), values.as_ref()),
            },
            ColumnData::Constant { .. } => (EncodingMap::Const, col),
            _ => (EncodingMap::Flat, col),
        };
        let data = match &inner.data {
            ColumnData::FlatI32(v) => PhysData::I32(v),
            ColumnData::FlatI64(v) => PhysData::I64(v),
            ColumnData::FlatU64(v) => PhysData::U64(v),
            ColumnData::FlatI128(v) => PhysData::I128(v),
            ColumnData::FlatF64(v) => PhysData::F64(v),
            ColumnData::FlatBool(v) => PhysData::Bool(v),
            ColumnData::StringView { views, buffers } => PhysData::StringView {
                views,
                buffers: buffers.as_slice(),
            },
            ColumnData::Constant { value, .. } => PhysData::Constant(value),
            ColumnData::Variant(vc) => PhysData::Variant(vc.as_ref()),
            ColumnData::Struct { .. } | ColumnData::List { .. } | ColumnData::Dictionary { .. } => {
                PhysData::Nested
            }
        };
        Self {
            logical_type: inner.logical_type.unwrap_dict(),
            data,
            encoding,
            validity: col.validity(),
            absent: col.absent(),
            len: col.len(),
        }
    }

    /// Returns `true` if logical `row` is valid (neither `null` nor `absent`).
    #[inline(always)]
    #[must_use]
    pub(crate) fn is_valid(self, row: usize) -> bool {
        !matches!(self.data, PhysData::Constant(v) if v.is_null_or_absent())
            && self.validity.is_none_or(|bm| bm.is_valid(row))
    }

    /// Returns `true` if logical `row` is explicitly `absent`.
    #[inline(always)]
    #[must_use]
    pub(crate) fn is_absent(self, row: usize) -> bool {
        matches!(self.data, PhysData::Constant(ScalarValue::Absent))
            || self
                .absent
                .is_some_and(|bm| row < bm.len() && bm.is_valid(row))
    }

    /// Borrows logical `row` as a zero-allocation [`ValueView`] (`None` for nested/container rows).
    #[inline(never)]
    #[must_use]
    pub(crate) fn row_view(self, row: usize) -> Option<ValueView<'a>> {
        if !self.is_valid(row) {
            return Some(if self.is_absent(row) {
                ValueView::Absent
            } else {
                ValueView::Null
            });
        }
        let idx = self.encoding.map_row(row);
        Some(match self.data {
            PhysData::I32(v) => match *self.logical_type {
                LogicalType::Date32 => ValueView::Date32(v[idx]),
                LogicalType::Decimal { precision, scale } => {
                    ValueView::decimal128(i128::from(v[idx]), precision, scale)
                }
                _ => ValueView::Int32(v[idx]),
            },
            PhysData::I64(v) => match *self.logical_type {
                LogicalType::Timestamp64 { unit, tz_id } => ValueView::Timestamp64 {
                    ticks: v[idx],
                    unit,
                    tz_id,
                },
                LogicalType::Decimal { precision, scale } => {
                    ValueView::decimal128(i128::from(v[idx]), precision, scale)
                }
                _ => ValueView::Int64(v[idx]),
            },
            PhysData::U64(v) => ValueView::UInt64(v[idx]),
            PhysData::I128(v) => match *self.logical_type {
                LogicalType::Decimal { precision, scale } => {
                    ValueView::decimal128(v[idx], precision, scale)
                }
                _ => ValueView::int128(v[idx]),
            },
            PhysData::F64(v) => ValueView::Float64(v[idx]),
            PhysData::Bool(v) => ValueView::Bool(v[idx] != 0),
            PhysData::StringView { views, buffers } => {
                let b = views[idx].as_bytes(buffers);
                if matches!(self.logical_type, LogicalType::Binary) {
                    ValueView::Binary(b)
                } else {
                    ValueView::Utf8(b)
                }
            }
            PhysData::Constant(s) => s.as_view(),
            PhysData::Variant(vc) => match vc.value_ref(idx) {
                Some(vr) => vr.as_value_view()?,
                None => ValueView::Null,
            },
            PhysData::Nested => return None,
        })
    }

    /// Borrows raw bytes for logical `row` of a `Utf8`/`Binary` column.
    #[inline]
    #[must_use]
    pub(crate) fn row_bytes(self, row: usize) -> Option<&'a [u8]> {
        let idx = self.encoding.map_row(row);
        match self.data {
            PhysData::StringView { views, buffers } => Some(views[idx].as_bytes(buffers)),
            PhysData::Constant(s) => s.as_view().as_bytes(),
            _ => None,
        }
    }

    /// Decodes a [`VariantRef`] at logical `row` if backed by `Variant` or `Constant(Variant)`.
    #[inline]
    #[must_use]
    pub(crate) fn row_variant_ref(self, row: usize) -> Option<VariantRef<'a>> {
        let idx = self.encoding.map_row(row);
        match self.data {
            PhysData::Variant(vc) => vc.value_ref(idx),
            PhysData::Constant(sv @ ScalarValue::Variant(_)) => sv
                .variant_parts()
                .and_then(|(m, raw)| VariantRef::decode(m, raw)),
            _ => None,
        }
    }

    impl_as_num_cow!(as_i32_cow, i32, I32, 0);
    impl_as_num_cow!(as_i64_cow, i64, I64, 0);
    impl_as_num_cow!(as_u64_cow, u64, U64, 0);
    impl_as_num_cow!(as_i128_cow, i128, I128, 0);
    impl_as_num_cow!(as_f64_cow, f64, F64, 0.0);
}

/// Branchless `unsafe` 64-lane compaction of `mask` (ANDed with `valid_word`) into `sel_out`.
#[inline(never)]
pub(crate) fn compact_mask64_valid(
    mask: &[u8; 64],
    valid_word: u64,
    row_base: u32,
    sel_out: &mut Vec<u32>,
) {
    let base = sel_out.len();
    sel_out.reserve(64);
    let dst = sel_out.as_mut_ptr();
    let mut n = 0usize;
    if valid_word == u64::MAX {
        for (j, &m) in mask.iter().enumerate() {
            // SAFETY: `n <= j < 64`, so `base + n < base + 64 <= sel_out.capacity()`.
            unsafe { dst.add(base + n).write(row_base + j as u32) };
            n += usize::from(m != 0);
        }
    } else {
        for (j, &m) in mask.iter().enumerate() {
            // SAFETY: `n <= j < 64`, so `base + n < base + 64 <= sel_out.capacity()`.
            unsafe { dst.add(base + n).write(row_base + j as u32) };
            n += usize::from((m != 0) & (((valid_word >> j) & 1) != 0));
        }
    }
    // SAFETY: Every element in `base..base + n` was written above and `n <= 64`.
    unsafe { sel_out.set_len(base + n) };
}

/// Appends every active row index satisfying `pred(row)` into `sel_out` using branchless stores.
#[inline]
pub(crate) fn push_where(
    sel_in: Option<&[u32]>,
    raw_len: usize,
    sel_out: &mut Vec<u32>,
    mut pred: impl FnMut(usize) -> bool,
) {
    let max_out = sel_in.map_or(raw_len, <[u32]>::len);
    if max_out == 0 {
        return;
    }
    let base = sel_out.len();
    sel_out.reserve(max_out);
    let dst = sel_out.as_mut_ptr();
    let mut n = 0usize;
    match sel_in {
        None => {
            for r in 0..raw_len {
                let keep = pred(r);
                // SAFETY: `n <= r < raw_len == max_out`, so `base + n < sel_out.capacity()`.
                unsafe { dst.add(base + n).write(r as u32) };
                n += usize::from(keep);
            }
        }
        Some(sel) => {
            for &r in sel {
                let keep = pred(r as usize);
                // SAFETY: `n < sel.len() == max_out`, so `base + n < sel_out.capacity()`.
                unsafe { dst.add(base + n).write(r) };
                n += usize::from(keep);
            }
        }
    }
    // SAFETY: Every element in `base..base + n` was written above and `n <= max_out`.
    unsafe { sel_out.set_len(base + n) };
}

/// Evaluates `pred(vals[row])` over `vals[..raw_len]` respecting `sel_in` and optional `validity`.
#[inline]
pub(crate) fn eval_flat_where<T: Copy>(
    vals: &[T],
    validity: Option<&ValidityBitmap>,
    sel_in: Option<&[u32]>,
    raw_len: usize,
    sel_out: &mut Vec<u32>,
    mut pred: impl FnMut(T) -> bool,
) {
    if raw_len == 0 {
        return;
    }
    let words = validity.map(ValidityBitmap::words);
    if let Some(sel) = sel_in {
        push_where(Some(sel), raw_len, sel_out, |r| {
            words.is_none_or(|ws| ((ws[r >> 6] >> (r & 63)) & 1) != 0) & pred(vals[r])
        });
        return;
    }
    let (chunks, rem) = vals[..raw_len].as_chunks::<64>();
    for (blk, chunk) in chunks.iter().enumerate() {
        let w = words.map_or(u64::MAX, |ws| ws[blk]);
        if w == 0 {
            continue;
        }
        let mut mask = [0u8; 64];
        for (m, &v) in mask.iter_mut().zip(chunk) {
            *m = u8::from(pred(v));
        }
        compact_mask64_valid(&mask, w, (blk * 64) as u32, sel_out);
    }
    let tail = chunks.len() * 64;
    if !rem.is_empty()
        && let w = words.map_or(u64::MAX, |ws| ws[chunks.len()])
        && w != 0
    {
        for (j, &v) in rem.iter().enumerate() {
            if (((w >> j) & 1) != 0) && pred(v) {
                sel_out.push((tail + j) as u32);
            }
        }
    }
}

#[inline(always)]
fn eval_ord_op<T: PartialOrd>(a: T, b: T, cmp: CmpOp) -> bool {
    match cmp {
        CmpOp::Eq => a == b,
        CmpOp::Ne => a != b,
        CmpOp::Lt => a < b,
        CmpOp::Le => a <= b,
        CmpOp::Gt => a > b,
        CmpOp::Ge => a >= b,
    }
}

macro_rules! fill_cmp_mask64 {
    ($cmp:expr, $mask:ident, |$j:ident| $lhs:expr, $rhs:expr) => {
        match $cmp {
            CmpOp::Eq => {
                for $j in 0..64 {
                    $mask[$j] = u8::from($lhs == $rhs);
                }
            }
            CmpOp::Ne => {
                for $j in 0..64 {
                    $mask[$j] = u8::from($lhs != $rhs);
                }
            }
            CmpOp::Lt => {
                for $j in 0..64 {
                    $mask[$j] = u8::from($lhs < $rhs);
                }
            }
            CmpOp::Le => {
                for $j in 0..64 {
                    $mask[$j] = u8::from($lhs <= $rhs);
                }
            }
            CmpOp::Gt => {
                for $j in 0..64 {
                    $mask[$j] = u8::from($lhs > $rhs);
                }
            }
            CmpOp::Ge => {
                for $j in 0..64 {
                    $mask[$j] = u8::from($lhs >= $rhs);
                }
            }
        }
    };
}

/// Evaluates `vals[r] <cmp> rhs` with auto-vectorized 64-lane comparisons and ONE shared
/// compaction/tail/selection loop per `T`.
#[inline(never)]
pub(crate) fn eval_ord_cmp_flat<T: Copy + PartialOrd>(
    vals: &[T],
    validity: Option<&ValidityBitmap>,
    cmp: CmpOp,
    rhs: T,
    sel_in: Option<&[u32]>,
    raw_len: usize,
    sel_out: &mut Vec<u32>,
) {
    if raw_len == 0 {
        return;
    }
    let words = validity.map(ValidityBitmap::words);
    if let Some(sel) = sel_in {
        push_where(Some(sel), raw_len, sel_out, |r| {
            words.is_none_or(|ws| ((ws[r >> 6] >> (r & 63)) & 1) != 0)
                & eval_ord_op(vals[r], rhs, cmp)
        });
        return;
    }
    let (chunks, rem) = vals[..raw_len].as_chunks::<64>();
    for (blk, chunk) in chunks.iter().enumerate() {
        let w = words.map_or(u64::MAX, |ws| ws[blk]);
        if w == 0 {
            continue;
        }
        let mut mask = [0u8; 64];
        fill_cmp_mask64!(cmp, mask, |j| chunk[j], rhs);
        compact_mask64_valid(&mask, w, (blk * 64) as u32, sel_out);
    }
    let tail = chunks.len() * 64;
    if !rem.is_empty()
        && let w = words.map_or(u64::MAX, |ws| ws[chunks.len()])
        && w != 0
    {
        for (j, &v) in rem.iter().enumerate() {
            if (((w >> j) & 1) != 0) && eval_ord_op(v, rhs, cmp) {
                sel_out.push((tail + j) as u32);
            }
        }
    }
}

/// Evaluates `a[r] <cmp> b[r]` across two flat all-valid slices with auto-vectorized 64-lane
/// comparisons and ONE shared compaction/tail/selection loop per `T`.
#[allow(dead_code)]
#[inline(never)]
pub(crate) fn eval_ord_cmp_pair<T: Copy + PartialOrd>(
    a: &[T],
    b: &[T],
    cmp: CmpOp,
    sel_in: Option<&[u32]>,
    raw_len: usize,
    sel_out: &mut Vec<u32>,
) {
    if raw_len == 0 {
        return;
    }
    if let Some(sel) = sel_in {
        push_where(Some(sel), raw_len, sel_out, |i| {
            eval_ord_op(a[i], b[i], cmp)
        });
        return;
    }
    let ((ca, ra), (cb, rb)) = (
        a[..raw_len].as_chunks::<64>(),
        b[..raw_len].as_chunks::<64>(),
    );
    for (blk, (xa, xb)) in ca.iter().zip(cb).enumerate() {
        let mut mask = [0u8; 64];
        fill_cmp_mask64!(cmp, mask, |j| xa[j], xb[j]);
        compact_mask64_valid(&mask, u64::MAX, (blk * 64) as u32, sel_out);
    }
    let tail = ca.len() * 64;
    for j in 0..ra.len() {
        if eval_ord_op(ra[j], rb[j], cmp) {
            sel_out.push((tail + j) as u32);
        }
    }
}

#[allow(dead_code)]
#[inline(never)]
fn gather_slice_with_keys<T: Copy>(
    src: &[T],
    keys: &DictKeys,
    validity: Option<&ValidityBitmap>,
    len: usize,
    zero: T,
) -> Vec<T> {
    (0..len)
        .map(|i| {
            if validity.is_none_or(|bm| bm.is_valid(i)) {
                src[keys.get(i)]
            } else {
                zero
            }
        })
        .collect()
}

/// Materializes `Dictionary` and scalar `Constant` columns into dense flat [`ColumnVector`]s
/// while preserving both `validity` and `absent` bitmaps.
#[allow(dead_code)]
pub(crate) fn materialize_flat_col<'src>(
    col: &ColumnVector<'src>,
    len: usize,
) -> ColumnVector<'src> {
    match &col.data {
        ColumnData::Constant { value, .. } if value.is_null_or_absent() => {
            ColumnVector::with_validity_and_absent(
                LogicalType::Null,
                ColumnData::Constant {
                    value: value.clone(),
                    len,
                },
                (len > 0).then(|| ValidityBitmap::all_null(len)),
                (value.is_absent() && len > 0).then(|| Box::new(ValidityBitmap::all_valid(len))),
            )
        }
        ColumnData::Constant { value, .. } => {
            let data = match *value {
                ScalarValue::Bool(b) => ColumnData::FlatBool(vec![u8::from(b); len]),
                ScalarValue::Int32(v) | ScalarValue::Date32(v) => ColumnData::FlatI32(vec![v; len]),
                ScalarValue::Int64(v) | ScalarValue::Timestamp64 { ticks: v, .. } => {
                    ColumnData::FlatI64(vec![v; len])
                }
                ScalarValue::UInt64(v) => ColumnData::FlatU64(vec![v; len]),
                ScalarValue::Int128(v) | ScalarValue::Decimal128 { value: v, .. } => {
                    ColumnData::FlatI128(vec![v; len])
                }
                ScalarValue::Float64(v) => ColumnData::FlatF64(vec![v; len]),
                _ => return col.clone(),
            };
            ColumnVector::with_validity_and_absent(
                value.logical_type(),
                data,
                col.validity().cloned(),
                col.absent().cloned().map(Box::new),
            )
        }
        ColumnData::Dictionary { keys, values } => {
            let (val_bm, abs_bm, vref) = (
                col.validity().cloned(),
                col.absent().cloned().map(Box::new),
                col.validity(),
            );
            macro_rules! g {
                ($s:expr, $z:expr) => {
                    gather_slice_with_keys($s, keys, vref, len, $z)
                };
            }
            let data = match &values.data {
                ColumnData::FlatI32(s) => ColumnData::FlatI32(g!(s, 0)),
                ColumnData::FlatI64(s) => ColumnData::FlatI64(g!(s, 0)),
                ColumnData::FlatU64(s) => ColumnData::FlatU64(g!(s, 0)),
                ColumnData::FlatI128(s) => ColumnData::FlatI128(g!(s, 0)),
                ColumnData::FlatF64(s) => ColumnData::FlatF64(g!(s, 0.0)),
                ColumnData::FlatBool(s) => ColumnData::FlatBool(g!(s, 0)),
                ColumnData::StringView { views, buffers } => ColumnData::StringView {
                    views: g!(views, StringView::EMPTY),
                    buffers: buffers.clone(),
                },
                _ => return col.clone(),
            };
            ColumnVector::with_validity_and_absent(
                values.logical_type.clone(),
                data,
                val_bm,
                abs_bm,
            )
        }
        _ => col.clone(),
    }
}
