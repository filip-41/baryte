//! Aggregate accumulator state types, vectorized per-group updates, and scalar extractors.

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::ir::AggOp;
use crate::model::columnar::hash::hash_col_row;
use crate::model::columnar::{
    BufferBackingList, ColumnData, ColumnVector, LogicalType, ScalarValue, StringView,
    VARIANT_EMPTY_METADATA, ValidityBitmap, VariantColumn, VectorBatch, decode_variant_framed,
    frame_variant_into,
};

use super::super::EngineError;
#[cfg(test)]
pub(super) use super::super::eval_ops::decimal_to_f64_wide;
pub(super) use super::super::eval_ops::{
    VariantNum, cmp_framed_variant_minmax, decimal_to_f64, extract_col_bool as extract_bool,
    extract_col_bytes as extract_bytes, extract_col_f64 as extract_f64,
    extract_col_i64 as extract_i64, extract_col_i128 as extract_i128, extract_variant_num, f64_max,
    f64_min,
};
use super::super::row_store::{append_arena_view, flush_arena_chunk};
use super::super::sketches::{DdSketch, KLL_DEFAULT_K, KllSketch, UltraLogLog};
use super::super::sort::{
    col_row_is_null, flush_col_arena, push_default_slot, push_scalar_into_col_data,
};
use super::super::unwrap_dict_type;

pub(super) const SKETCH_HASH_SEED: u64 = 0x517c_c1b7_2722_0a95;

#[inline(always)]
pub(super) fn prefetch_write<T>(ptr: *const T) {
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    // SAFETY: `prfm pstl1keep` is a non-faulting write prefetch hint with no side effects.
    unsafe {
        core::arch::asm!("prfm pstl1keep, [{p}]", p = in(reg) ptr, options(nostack, readonly, preserves_flags));
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    // SAFETY: `_mm_prefetch` is a non-faulting prefetch hint on baseline x86_64 SSE.
    unsafe {
        core::arch::x86_64::_mm_prefetch(ptr.cast::<i8>(), core::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(not(any(
        all(target_arch = "aarch64", not(miri)),
        all(target_arch = "x86_64", not(miri))
    )))]
    let _ = ptr;
}

#[inline(always)]
pub(super) fn prefetch_read<T>(ptr: *const T) {
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    // SAFETY: `prfm pldl1keep` is a non-faulting read prefetch hint with no side effects.
    unsafe {
        core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) ptr, options(nostack, readonly, preserves_flags));
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    // SAFETY: `_mm_prefetch` is a non-faulting prefetch hint on baseline x86_64 SSE.
    unsafe {
        core::arch::x86_64::_mm_prefetch(ptr.cast::<i8>(), core::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(not(any(
        all(target_arch = "aarch64", not(miri)),
        all(target_arch = "x86_64", not(miri))
    )))]
    let _ = ptr;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum AggStateKind {
    Count,
    SumAvgI128(bool, i8),
    SumAvgF64(bool),
    SumAvgVariant(bool),
    MinMaxI64(bool),
    MinMaxI128(bool),
    MinMaxF64(bool),
    MinMaxBytes(bool, bool),
    ApproxCountDistinct,
    ApproxQuantile(u64),
    ApproxQuantileRel(u64, u64),
    Grouping,
}

pub(super) fn agg_state_kind(
    op: AggOp,
    input_schema: &[LogicalType],
) -> Result<AggStateKind, EngineError> {
    match op {
        AggOp::CountStar | AggOp::Count(_) => Ok(AggStateKind::Count),
        AggOp::ApproxCountDistinct(_) => Ok(AggStateKind::ApproxCountDistinct),
        AggOp::ApproxQuantile { q, .. } => {
            if !q.is_finite() || !(0.0..=1.0).contains(&q) {
                return Err(EngineError::InvalidPlan(
                    "APPROX_QUANTILE fraction q must be in [0.0, 1.0]",
                ));
            }
            Ok(AggStateKind::ApproxQuantile(q.to_bits()))
        }
        AggOp::ApproxQuantileRel { col, q, alpha } => {
            if !q.is_finite() || !(0.0..=1.0).contains(&q) {
                return Err(EngineError::InvalidPlan(
                    "APPROX_QUANTILE_REL fraction q must be in [0.0, 1.0]",
                ));
            }
            if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
                return Err(EngineError::InvalidPlan(
                    "APPROX_QUANTILE_REL alpha must be in (0.0, 1.0)",
                ));
            }
            let base = unwrap_dict_type(&input_schema[col]);
            if base.is_numeric() || base == LogicalType::Variant {
                Ok(AggStateKind::ApproxQuantileRel(
                    q.to_bits(),
                    alpha.to_bits(),
                ))
            } else {
                Err(EngineError::TypeMismatch(
                    "APPROX_QUANTILE_REL requires a numeric column",
                ))
            }
        }
        AggOp::CountDistinct(_) | AggOp::SumDistinct(_) | AggOp::AvgDistinct(_) => Err(
            EngineError::InvalidPlan("distinct aggregates must execute via aggregate_batches"),
        ),
        AggOp::Grouping(_) | AggOp::GroupingOrdered { .. } => Ok(AggStateKind::Grouping),
        AggOp::Sum(c) | AggOp::Avg(c) => {
            let is_avg = matches!(op, AggOp::Avg(_));
            match unwrap_dict_type(&input_schema[c]) {
                LogicalType::Float64 => Ok(AggStateKind::SumAvgF64(is_avg)),
                LogicalType::Variant => Ok(AggStateKind::SumAvgVariant(is_avg)),
                LogicalType::Int32 | LogicalType::Int64 | LogicalType::UInt64 => {
                    Ok(AggStateKind::SumAvgI128(is_avg, 0))
                }
                LogicalType::Decimal { scale, .. } => Ok(AggStateKind::SumAvgI128(is_avg, scale)),
                _ => Err(EngineError::TypeMismatch(if is_avg {
                    "AVG requires a numeric column"
                } else {
                    "SUM requires a numeric column"
                })),
            }
        }
        AggOp::Min(c) | AggOp::Max(c) => {
            let is_max = matches!(op, AggOp::Max(_));
            match unwrap_dict_type(&input_schema[c]) {
                LogicalType::Int32
                | LogicalType::Date32
                | LogicalType::Int64
                | LogicalType::Timestamp64 { .. }
                | LogicalType::Bool
                | LogicalType::Decimal {
                    precision: 0..=18, ..
                } => Ok(AggStateKind::MinMaxI64(is_max)),
                LogicalType::UInt64 | LogicalType::Decimal { .. } => {
                    Ok(AggStateKind::MinMaxI128(is_max))
                }
                LogicalType::Float64 => Ok(AggStateKind::MinMaxF64(is_max)),
                LogicalType::Utf8 | LogicalType::Binary => {
                    Ok(AggStateKind::MinMaxBytes(is_max, false))
                }
                LogicalType::Variant => Ok(AggStateKind::MinMaxBytes(is_max, true)),
                _ => Err(EngineError::TypeMismatch(if is_max {
                    "unsupported type for MAX"
                } else {
                    "unsupported type for MIN"
                })),
            }
        }
    }
}

#[inline]
pub(super) fn extract_numeric_f64(
    col: &ColumnVector<'_>,
    phys: usize,
    dec_scale: Option<i8>,
) -> Option<f64> {
    if let Some(sc) = dec_scale {
        extract_i128(col, phys).map(|x| decimal_to_f64(x, sc))
    } else {
        extract_f64(col, phys)
    }
}

#[inline]
pub(super) fn col_decimal_scale(col: &ColumnVector<'_>) -> Option<i8> {
    match unwrap_dict_type(&col.logical_type) {
        LogicalType::Decimal { scale, .. } => Some(scale),
        _ => None,
    }
}

#[inline]
pub(super) fn extract_variant_framed(col: &ColumnVector<'_>, row: usize) -> Option<Vec<u8>> {
    match &col.data {
        ColumnData::Variant(vc) => {
            let mut out = Vec::new();
            frame_variant_into(vc.meta_for_row(row), vc.raw_value(row), &mut out);
            Some(out)
        }
        ColumnData::Dictionary { keys, values } => extract_variant_framed(values, keys.get(row)),
        ColumnData::Constant {
            value: ScalarValue::Variant(b),
            ..
        } => Some(b.clone()),
        _ => None,
    }
}

/// Materializes framed VARIANT rows (`Option<Vec<u8>>`) into a [`ColumnVector`] owning its own
/// per-column buffers and [`crate::model::columnar::VariantMeta`].
pub(super) fn build_variant_column_from_framed(
    items: Vec<Option<Vec<u8>>>,
) -> ColumnVector<'static> {
    let n = items.len();
    let (mut vc, mut bm, mut any_null, mut arena) = (
        VariantColumn::with_capacity(n),
        ValidityBitmap::all_valid(n),
        false,
        Vec::new(),
    );
    for (i, item) in items.into_iter().enumerate() {
        let Some(framed) = item else {
            bm.set_null(i);
            any_null = true;
            vc.push_null_row();
            continue;
        };
        let (meta, raw) =
            decode_variant_framed(&framed).unwrap_or((&VARIANT_EMPTY_METADATA[..], &[]));
        vc.metadata.push_row_meta(i, meta);
        let sv = append_arena_view(raw, &mut arena, &mut vc.buffers, None)
            .expect("variant aggregate arena exceeded u32::MAX");
        vc.values.push(sv);
    }
    let _ = flush_arena_chunk(&mut arena, &mut vc.buffers, None);
    ColumnVector::with_validity(
        LogicalType::Variant,
        ColumnData::Variant(Box::new(vc)),
        any_null.then_some(bm),
    )
}

#[inline(always)]
fn better_bytes(cand: &[u8], cur: &[u8], is_max: bool, is_variant: bool) -> bool {
    let want = if is_max {
        Ordering::Greater
    } else {
        Ordering::Less
    };
    if is_variant {
        cmp_framed_variant_minmax(cand, cur) == want
    } else {
        cand.cmp(cur) == want
    }
}

/// Builds the full columnar schema (`[UInt64 (hash), key_cols..., agg_state_cols...]`) for
/// partial aggregate batches.
pub(super) fn partial_batch_schema(
    key_types: &[LogicalType],
    agg_kinds: &[AggStateKind],
) -> Vec<LogicalType> {
    let dec38 = LogicalType::Decimal {
        precision: 38,
        scale: 0,
    };
    let mut out = Vec::with_capacity(1 + key_types.len() + agg_kinds.len() * 2);
    out.push(LogicalType::UInt64);
    out.extend(key_types.iter().cloned());
    for &kind in agg_kinds {
        match kind {
            AggStateKind::Count | AggStateKind::MinMaxI64(_) | AggStateKind::Grouping => {
                out.push(LogicalType::Int64)
            }
            AggStateKind::SumAvgI128(_, _) => out.extend([dec38.clone(), LogicalType::UInt64]),
            AggStateKind::SumAvgF64(_) => out.extend([LogicalType::Float64, LogicalType::UInt64]),
            AggStateKind::SumAvgVariant(_) => {
                out.extend([dec38.clone(), LogicalType::Float64, LogicalType::UInt64])
            }
            AggStateKind::MinMaxI128(_) => out.push(dec38.clone()),
            AggStateKind::MinMaxF64(_) => out.push(LogicalType::Float64),
            AggStateKind::MinMaxBytes(_, false)
            | AggStateKind::ApproxCountDistinct
            | AggStateKind::ApproxQuantile(_)
            | AggStateKind::ApproxQuantileRel(_, _) => out.push(LogicalType::Binary),
            AggStateKind::MinMaxBytes(_, true) => out.push(LogicalType::Variant),
        }
    }
    out
}

pub(super) enum GroupAggCol {
    Count(Vec<i64>),
    SumI128(Vec<i128>, Vec<u8>),
    SumF64(Vec<f64>, Vec<u8>),
    AvgI128(Vec<i128>, Vec<u64>, i8),
    AvgF64(Vec<f64>, Vec<u64>),
    SumAvgVariant(Vec<i128>, Vec<f64>, Vec<u64>, bool),
    MinMaxI64(Vec<i64>, Vec<u8>, bool),
    MinMaxI128(Vec<i128>, Vec<u8>, bool),
    MinMaxF64(Vec<f64>, Vec<u8>, bool),
    MinMaxBytes(Vec<Option<Vec<u8>>>, bool, bool),
    ApproxCountDistinct(Vec<UltraLogLog>),
    ApproxQuantile(Vec<KllSketch>, f64),
    ApproxQuantileRel(Vec<DdSketch>, f64, f64),
    Grouping(Vec<i64>),
}

fn collect_nullable_f64(
    len: usize,
    items: impl Iterator<Item = Option<f64>>,
) -> ColumnVector<'static> {
    let (mut out, mut bm, mut any_null) = (
        Vec::with_capacity(len),
        ValidityBitmap::all_valid(len),
        false,
    );
    for (i, item) in items.enumerate() {
        match item {
            Some(v) => out.push(v),
            None => {
                bm.set_null(i);
                any_null = true;
                out.push(0.0);
            }
        }
    }
    ColumnVector::with_validity(
        LogicalType::Float64,
        ColumnData::FlatF64(out),
        any_null.then_some(bm),
    )
}

pub(super) fn unpack_i64_col(
    out_ty: LogicalType,
    val: Vec<i64>,
    bm: Option<ValidityBitmap>,
) -> ColumnVector<'static> {
    let data = match unwrap_dict_type(&out_ty) {
        LogicalType::Bool => {
            ColumnData::FlatBool(val.into_iter().map(|v| u8::from(v != 0)).collect())
        }
        LogicalType::Int32
        | LogicalType::Date32
        | LogicalType::Decimal {
            precision: 0..=9, ..
        } => ColumnData::FlatI32(val.into_iter().map(|v| v as i32).collect()),
        _ => ColumnData::FlatI64(val),
    };
    ColumnVector::with_validity(out_ty, data, bm)
}

pub(super) fn unpack_i128_col(
    out_ty: LogicalType,
    val: Vec<i128>,
    bm: Option<ValidityBitmap>,
) -> ColumnVector<'static> {
    let data = if matches!(unwrap_dict_type(&out_ty), LogicalType::UInt64) {
        ColumnData::FlatU64(val.into_iter().map(|v| v as u64).collect())
    } else {
        ColumnData::FlatI128(val)
    };
    ColumnVector::with_validity(out_ty, data, bm)
}

fn encode_opt_blobs(
    out_ty: LogicalType,
    n: usize,
    mut next_bytes: impl FnMut(usize, &mut Vec<u8>) -> bool,
) -> ColumnVector<'static> {
    let (mut views, mut buffers, mut bm, mut any_null, mut arena, mut tmp) = (
        Vec::with_capacity(n),
        BufferBackingList::Empty,
        ValidityBitmap::all_valid(n),
        false,
        Vec::new(),
        Vec::new(),
    );
    for i in 0..n {
        tmp.clear();
        if next_bytes(i, &mut tmp) {
            views.push(
                append_arena_view(&tmp, &mut arena, &mut buffers, None)
                    .expect("aggregate bytes arena exceeded u32::MAX"),
            );
        } else {
            bm.set_null(i);
            any_null = true;
            views.push(StringView::EMPTY);
        }
    }
    let _ = flush_arena_chunk(&mut arena, &mut buffers, None);
    ColumnVector::with_validity(
        out_ty,
        ColumnData::StringView { views, buffers },
        any_null.then_some(bm),
    )
}

fn avg_col_from_iter(len: usize, items: impl Iterator<Item = (f64, u64)>) -> ColumnVector<'static> {
    collect_nullable_f64(len, items.map(|(s, c)| (c != 0).then_some(s / c as f64)))
}

impl GroupAggCol {
    pub(super) fn new(kind: AggStateKind) -> Self {
        match kind {
            AggStateKind::Count => Self::Count(Vec::new()),
            AggStateKind::SumAvgI128(false, _) => Self::SumI128(Vec::new(), Vec::new()),
            AggStateKind::SumAvgI128(true, scale) => Self::AvgI128(Vec::new(), Vec::new(), scale),
            AggStateKind::SumAvgF64(false) => Self::SumF64(Vec::new(), Vec::new()),
            AggStateKind::SumAvgF64(true) => Self::AvgF64(Vec::new(), Vec::new()),
            AggStateKind::SumAvgVariant(a) => {
                Self::SumAvgVariant(Vec::new(), Vec::new(), Vec::new(), a)
            }
            AggStateKind::MinMaxI64(m) => Self::MinMaxI64(Vec::new(), Vec::new(), m),
            AggStateKind::MinMaxI128(m) => Self::MinMaxI128(Vec::new(), Vec::new(), m),
            AggStateKind::MinMaxF64(m) => Self::MinMaxF64(Vec::new(), Vec::new(), m),
            AggStateKind::MinMaxBytes(m, v) => Self::MinMaxBytes(Vec::new(), m, v),
            AggStateKind::ApproxCountDistinct => Self::ApproxCountDistinct(Vec::new()),
            AggStateKind::ApproxQuantile(q_bits) => {
                Self::ApproxQuantile(Vec::new(), f64::from_bits(q_bits))
            }
            AggStateKind::ApproxQuantileRel(q_bits, a_bits) => {
                Self::ApproxQuantileRel(Vec::new(), f64::from_bits(q_bits), f64::from_bits(a_bits))
            }
            AggStateKind::Grouping => Self::Grouping(Vec::new()),
        }
    }

    #[inline]
    fn push_empty(&mut self) {
        macro_rules! push2 {
            ($a:expr, $b:expr, $z:expr) => {{
                $a.push($z);
                $b.push(0);
            }};
        }
        match self {
            Self::Count(v) | Self::Grouping(v) => v.push(0),
            Self::SumI128(s, h) | Self::MinMaxI128(s, h, _) => push2!(s, h, 0),
            Self::SumF64(s, h) | Self::MinMaxF64(s, h, _) => push2!(s, h, 0.0),
            Self::AvgI128(s, c, _) => push2!(s, c, 0),
            Self::AvgF64(s, c) => push2!(s, c, 0.0),
            Self::SumAvgVariant(i, f, c, _) => {
                i.push(0);
                f.push(0.0);
                c.push(0);
            }
            Self::MinMaxI64(v, h, _) => push2!(v, h, 0),
            Self::MinMaxBytes(v, _, _) => v.push(None),
            Self::ApproxCountDistinct(v) => v.push(UltraLogLog::new()),
            Self::ApproxQuantile(v, _) => {
                let seed = SKETCH_HASH_SEED.wrapping_add(v.len() as u64);
                v.push(KllSketch::new(KLL_DEFAULT_K, seed));
            }
            Self::ApproxQuantileRel(v, _, alpha) => v.push(DdSketch::new(*alpha)),
        }
    }

    pub(super) fn estimated_bytes(&self) -> usize {
        match self {
            Self::Count(v) | Self::Grouping(v) => v.capacity() * 8,
            Self::SumI128(v, h) | Self::MinMaxI128(v, h, _) => v.capacity() * 16 + h.capacity(),
            Self::SumF64(v, h) | Self::MinMaxF64(v, h, _) => v.capacity() * 8 + h.capacity(),
            Self::AvgI128(s, c, _) => s.capacity() * 16 + c.capacity() * 8,
            Self::AvgF64(s, c) => s.capacity() * 8 + c.capacity() * 8,
            Self::SumAvgVariant(i, f, c, _) => {
                i.capacity() * 16 + f.capacity() * 8 + c.capacity() * 8
            }
            Self::MinMaxI64(v, h, _) => v.capacity() * 8 + h.capacity(),
            Self::MinMaxBytes(v, _, _) => {
                v.capacity() * 24
                    + v.iter()
                        .map(|o| o.as_ref().map_or(0, Vec::capacity))
                        .sum::<usize>()
            }
            Self::ApproxCountDistinct(v) => {
                v.capacity() * 32 + v.iter().map(UltraLogLog::estimated_bytes).sum::<usize>()
            }
            Self::ApproxQuantile(v, _) => {
                v.capacity() * 64 + v.iter().map(KllSketch::estimated_bytes).sum::<usize>()
            }
            Self::ApproxQuantileRel(v, _, _) => {
                v.capacity() * 64 + v.iter().map(DdSketch::estimated_bytes).sum::<usize>()
            }
        }
    }

    pub(super) fn into_partial_columns(self, out: &mut Vec<ColumnVector<'static>>) {
        let dec38 = LogicalType::Decimal {
            precision: 38,
            scale: 0,
        };
        let u64_col = |v: Vec<u64>| ColumnVector::new(LogicalType::UInt64, ColumnData::FlatU64(v));
        macro_rules! push_mm {
            ($ty:expr, $var:ident, $v:expr, $h:expr) => {
                out.push(ColumnVector::with_validity(
                    $ty,
                    ColumnData::$var($v),
                    ValidityBitmap::from_byte_flags(&$h, true),
                ))
            };
        }
        macro_rules! push_sum {
            ($ty:expr, $var:ident, $s:expr, $c:expr) => {{
                out.push(ColumnVector::new($ty, ColumnData::$var($s)));
                out.push(u64_col($c));
            }};
        }
        macro_rules! push_sketches {
            ($v:expr) => {
                out.push(encode_opt_blobs(LogicalType::Binary, $v.len(), |i, buf| {
                    $v[i].encode(buf);
                    true
                }))
            };
        }
        match self {
            Self::Count(v) | Self::Grouping(v) => out.push(ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64(v),
            )),
            Self::SumI128(s, h) => {
                push_sum!(dec38, FlatI128, s, h.into_iter().map(u64::from).collect())
            }
            Self::AvgI128(s, c, _) => push_sum!(dec38, FlatI128, s, c),
            Self::SumF64(s, h) => push_sum!(
                LogicalType::Float64,
                FlatF64,
                s,
                h.into_iter().map(u64::from).collect()
            ),
            Self::AvgF64(s, c) => push_sum!(LogicalType::Float64, FlatF64, s, c),
            Self::SumAvgVariant(i, f, c, _) => {
                out.push(ColumnVector::new(dec38, ColumnData::FlatI128(i)));
                push_sum!(LogicalType::Float64, FlatF64, f, c);
            }
            Self::MinMaxI64(v, h, _) => push_mm!(LogicalType::Int64, FlatI64, v, h),
            Self::MinMaxI128(v, h, _) => push_mm!(dec38, FlatI128, v, h),
            Self::MinMaxF64(v, h, _) => push_mm!(LogicalType::Float64, FlatF64, v, h),
            Self::MinMaxBytes(v, _, true) => out.push(build_variant_column_from_framed(v)),
            Self::MinMaxBytes(v, _, false) => {
                out.push(Self::MinMaxBytes(v, false, false).into_column(LogicalType::Binary));
            }
            Self::ApproxCountDistinct(v) => push_sketches!(v),
            Self::ApproxQuantile(v, _) => push_sketches!(v),
            Self::ApproxQuantileRel(v, _, _) => push_sketches!(v),
        }
    }

    pub(super) fn into_column(self, out_ty: LogicalType) -> ColumnVector<'static> {
        macro_rules! flat_valid {
            ($var:ident, $val:expr, $has:expr) => {
                ColumnVector::with_validity(
                    out_ty,
                    ColumnData::$var($val),
                    ValidityBitmap::from_byte_flags(&$has, true),
                )
            };
        }
        match self {
            Self::Count(v) | Self::Grouping(v) => {
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(v))
            }
            Self::ApproxCountDistinct(v) => ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64(v.iter().map(UltraLogLog::estimate_i64).collect()),
            ),
            Self::ApproxQuantile(v, q) => {
                let n = v.len();
                let mut dst = ColumnVector::new_empty(out_ty, n);
                let (mut bm, mut any_null, mut arena) =
                    (ValidityBitmap::all_valid(n), false, Vec::new());
                for (i, sk) in v.iter().enumerate() {
                    match sk.quantile(q) {
                        Some(val) if !val.is_null_or_absent() => {
                            push_scalar_into_col_data(&val, &mut dst.data, &mut arena);
                        }
                        _ => {
                            bm.set_null(i);
                            any_null = true;
                            push_default_slot(&mut dst.data);
                        }
                    }
                }
                let _ = flush_col_arena(&mut dst.data, &mut arena, None);
                dst.set_arrow_validity(any_null.then_some(bm));
                dst
            }
            Self::ApproxQuantileRel(v, q, _) => {
                collect_nullable_f64(v.len(), v.iter().map(|sk| sk.quantile(q)))
            }
            Self::SumI128(s, h) => flat_valid!(FlatI128, s, h),
            Self::MinMaxI128(s, h, _) => {
                unpack_i128_col(out_ty, s, ValidityBitmap::from_byte_flags(&h, true))
            }
            Self::SumF64(s, h) | Self::MinMaxF64(s, h, _) => flat_valid!(FlatF64, s, h),
            Self::MinMaxI64(val, has, _) => {
                unpack_i64_col(out_ty, val, ValidityBitmap::from_byte_flags(&has, true))
            }
            Self::AvgI128(s, c, scale) => avg_col_from_iter(
                s.len(),
                s.iter()
                    .zip(&c)
                    .map(|(&s, &c)| (decimal_to_f64(s, scale), c)),
            ),
            Self::AvgF64(s, c) => {
                avg_col_from_iter(s.len(), s.iter().zip(&c).map(|(&s, &c)| (s, c)))
            }
            Self::SumAvgVariant(int_sum, f64_sum, cnt, is_avg) => collect_nullable_f64(
                cnt.len(),
                int_sum
                    .into_iter()
                    .zip(f64_sum)
                    .zip(cnt)
                    .map(|((i, f), c)| {
                        (c != 0).then(|| {
                            let s = (i as f64) + f;
                            if is_avg { s / c as f64 } else { s }
                        })
                    }),
            ),
            Self::MinMaxBytes(v, _, true) => build_variant_column_from_framed(v),
            Self::MinMaxBytes(v, _, false) => encode_opt_blobs(out_ty, v.len(), |i, buf| {
                if let Some(b) = &v[i] {
                    buf.extend_from_slice(b);
                    true
                } else {
                    false
                }
            }),
        }
    }

    pub(super) fn merge_slot0(&mut self, other: &Self) -> Result<(), EngineError> {
        macro_rules! merge_mm0 {
            ($a:expr, $ha:expr, $b:expr, $hb:expr, $op:expr) => {
                if $hb[0] != 0 {
                    $a[0] = if $ha[0] == 0 {
                        $ha[0] = 1;
                        $b[0]
                    } else {
                        ($op)($a[0], $b[0])
                    };
                }
            };
        }
        match (self, other) {
            (Self::Count(a), Self::Count(b)) => a[0] += b[0],
            (Self::SumI128(sa, ha), Self::SumI128(sb, hb)) if hb[0] != 0 => {
                sa[0] = sa[0].checked_add(sb[0]).ok_or(EngineError::Overflow)?;
                ha[0] = 1;
            }
            (Self::AvgI128(sa, ca, _), Self::AvgI128(sb, cb, _)) if cb[0] > 0 => {
                sa[0] = sa[0].checked_add(sb[0]).ok_or(EngineError::Overflow)?;
                ca[0] += cb[0];
            }
            (Self::SumF64(sa, ha), Self::SumF64(sb, hb)) if hb[0] != 0 => {
                sa[0] += sb[0];
                ha[0] = 1;
            }
            (Self::AvgF64(sa, ca), Self::AvgF64(sb, cb)) if cb[0] > 0 => {
                sa[0] += sb[0];
                ca[0] += cb[0];
            }
            (Self::SumAvgVariant(ia, fa, ca, _), Self::SumAvgVariant(ib, fb, cb, _))
                if cb[0] > 0 =>
            {
                ia[0] = ia[0].checked_add(ib[0]).ok_or(EngineError::Overflow)?;
                fa[0] += fb[0];
                ca[0] += cb[0];
            }
            (Self::MinMaxI64(a, ha, m), Self::MinMaxI64(b, hb, _)) => {
                merge_mm0!(a, ha, b, hb, |x: i64, y| if *m {
                    x.max(y)
                } else {
                    x.min(y)
                });
            }
            (Self::MinMaxI128(a, ha, m), Self::MinMaxI128(b, hb, _)) => {
                merge_mm0!(a, ha, b, hb, |x: i128, y| if *m {
                    x.max(y)
                } else {
                    x.min(y)
                });
            }
            (Self::MinMaxF64(a, ha, m), Self::MinMaxF64(b, hb, _)) => {
                merge_mm0!(a, ha, b, hb, |x, y| if *m {
                    f64_max(x, y)
                } else {
                    f64_min(x, y)
                });
            }
            (Self::MinMaxBytes(a, m, v), Self::MinMaxBytes(b, _, _)) => {
                if let Some(cand) = b[0].as_deref()
                    && a[0]
                        .as_deref()
                        .is_none_or(|cur| better_bytes(cand, cur, *m, *v))
                {
                    a[0] = Some(cand.to_vec());
                }
            }
            (Self::ApproxCountDistinct(a), Self::ApproxCountDistinct(b)) => a[0].merge(&b[0]),
            (Self::ApproxQuantile(a, _), Self::ApproxQuantile(b, _)) => a[0].merge(&b[0]),
            (Self::ApproxQuantileRel(a, _, _), Self::ApproxQuantileRel(b, _, _)) => {
                a[0].merge(&b[0])
            }
            _ => {}
        }
        Ok(())
    }

    pub(super) fn update_op(
        &mut self,
        op: AggOp,
        batch: &VectorBatch<'_>,
        sel: Option<&[u32]>,
        group_ids: &[u32],
    ) -> Result<(), EngineError> {
        let n = group_ids.len();
        const PREFETCH_DIST: usize = 16;
        macro_rules! update_sum_avg {
            ($col:expr, $sum:expr, $mark:expr, $is_cnt:expr, $add:expr, $extract:expr, $($flat_var:ident => $conv:expr),+) => {{
                if sel.is_none() && $col.is_fast_all_valid() {
                    match &$col.data {
                        $(ColumnData::$flat_var(vals) => {
                            if $sum.len() > 4096 {
                                for i in 0..n {
                                    if let Some(&pg) = group_ids.get(i + PREFETCH_DIST) {
                                        let pg = pg as usize;
                                        if let Some(p) = $sum.get(pg) {
                                            prefetch_write(p);
                                        }
                                        if let Some(p) = $mark.get(pg) {
                                            prefetch_write(p);
                                        }
                                    }
                                    let g = group_ids[i] as usize;
                                    $sum[g] = ($add)($sum[g], ($conv)(vals[i]))?;
                                    if $is_cnt { $mark[g] += 1; } else { $mark[g] = 1; }
                                }
                            } else {
                                for i in 0..n {
                                    let g = group_ids[i] as usize;
                                    $sum[g] = ($add)($sum[g], ($conv)(vals[i]))?;
                                    if $is_cnt { $mark[g] += 1; } else { $mark[g] = 1; }
                                }
                            }
                            return Ok(());
                        })+
                        _ => {}
                    }
                }
                for i in 0..n {
                    let phys = sel.map_or(i, |s| s[i] as usize);
                    if !col_row_is_null($col, phys) && let Some(v) = ($extract)($col, phys) {
                        let g = group_ids[i] as usize;
                        $sum[g] = ($add)($sum[g], v)?;
                        if $is_cnt { $mark[g] += 1; } else { $mark[g] = 1; }
                    }
                }
            }};
        }
        macro_rules! update_mm {
            ($col:expr, $val:expr, $has:expr, $is_max:expr, $extract:expr, $min_fn:expr, $max_fn:expr $(, $($flat_var:ident => $conv:expr),+)?) => {{
                macro_rules! run_op {
                    ($op_fn:expr) => {
                        let op_fn = $op_fn;
                        $(
                            if sel.is_none() && $col.is_fast_all_valid() {
                                match &$col.data {
                                    $(ColumnData::$flat_var(vals) => {
                                        for i in 0..n {
                                            let g = group_ids[i] as usize;
                                            let v = ($conv)(vals[i]);
                                            $val[g] = if $has[g] == 0 { $has[g] = 1; v } else { op_fn($val[g], v) };
                                        }
                                        return Ok(());
                                    })+
                                    _ => {}
                                }
                            }
                        )?
                        for i in 0..n {
                            let phys = sel.map_or(i, |s| s[i] as usize);
                            if !col_row_is_null($col, phys) && let Some(v) = ($extract)($col, phys) {
                                let g = group_ids[i] as usize;
                                $val[g] = if $has[g] == 0 { $has[g] = 1; v } else { op_fn($val[g], v) };
                            }
                        }
                    };
                }
                if *$is_max { run_op!($max_fn); } else { run_op!($min_fn); }
            }};
        }
        match (op, self) {
            (AggOp::CountStar, Self::Count(counts)) => {
                if counts.len() > 4096 {
                    for i in 0..n {
                        if let Some(&pg) = group_ids.get(i + PREFETCH_DIST)
                            && let Some(p) = counts.get(pg as usize)
                        {
                            prefetch_write(p);
                        }
                        counts[group_ids[i] as usize] += 1;
                    }
                } else {
                    for &gid in group_ids {
                        counts[gid as usize] += 1;
                    }
                }
            }
            (AggOp::Count(c_idx), Self::Count(counts)) => {
                let col = &batch.columns[c_idx];
                if col.is_fast_all_valid()
                    && !matches!(
                        col.data,
                        ColumnData::Constant { .. }
                            | ColumnData::Dictionary { .. }
                            | ColumnData::Variant(_)
                    )
                {
                    for &gid in group_ids {
                        counts[gid as usize] += 1;
                    }
                } else {
                    for i in 0..n {
                        let phys = sel.map_or(i, |s| s[i] as usize);
                        if !col_row_is_null(col, phys) {
                            counts[group_ids[i] as usize] += 1;
                        }
                    }
                }
            }
            (AggOp::Sum(c), Self::SumI128(sum, has)) => {
                update_sum_avg!(&batch.columns[c], sum, has, false, |a: i128, b| a.checked_add(b).ok_or(EngineError::Overflow), extract_i128, FlatI128 => |x| x, FlatI64 => i128::from, FlatU64 => i128::from, FlatI32 => i128::from)
            }
            (AggOp::Avg(c), Self::AvgI128(sum, cnt, _)) => {
                update_sum_avg!(&batch.columns[c], sum, cnt, true, |a: i128, b| a.checked_add(b).ok_or(EngineError::Overflow), extract_i128, FlatI128 => |x| x, FlatI64 => i128::from, FlatU64 => i128::from, FlatI32 => i128::from)
            }
            (AggOp::Sum(c), Self::SumF64(sum, has)) => {
                update_sum_avg!(&batch.columns[c], sum, has, false, |a, b| Ok::<_, EngineError>(a + b), extract_f64, FlatF64 => |x| x)
            }
            (AggOp::Avg(c), Self::AvgF64(sum, cnt)) => {
                update_sum_avg!(&batch.columns[c], sum, cnt, true, |a, b| Ok::<_, EngineError>(a + b), extract_f64, FlatF64 => |x| x)
            }
            (AggOp::Sum(c) | AggOp::Avg(c), Self::SumAvgVariant(int_sum, f64_sum, cnt, _)) => {
                let col = &batch.columns[c];
                for i in 0..n {
                    let phys = sel.map_or(i, |s| s[i] as usize);
                    if !col_row_is_null(col, phys)
                        && let Some(num) = extract_variant_num(col, phys)
                    {
                        let g = group_ids[i] as usize;
                        match num {
                            VariantNum::Int(v) => {
                                int_sum[g] = int_sum[g]
                                    .checked_add(i128::from(v))
                                    .ok_or(EngineError::Overflow)?;
                            }
                            VariantNum::Float(v) => f64_sum[g] += v,
                        }
                        cnt[g] += 1;
                    }
                }
            }
            (AggOp::Min(c) | AggOp::Max(c), Self::MinMaxI64(val, has, is_max)) => {
                update_mm!(
                    &batch.columns[c],
                    val,
                    has,
                    is_max,
                    |col, p| extract_i64(col, p).or_else(|| extract_bool(col, p).map(i64::from)),
                    i64::min,
                    i64::max,
                    FlatI64 => |x| x,
                    FlatI32 => i64::from,
                    FlatBool => i64::from
                )
            }
            (AggOp::Min(c) | AggOp::Max(c), Self::MinMaxI128(val, has, is_max)) => {
                update_mm!(
                    &batch.columns[c],
                    val,
                    has,
                    is_max,
                    extract_i128,
                    i128::min,
                    i128::max,
                    FlatI128 => |x| x,
                    FlatU64 => i128::from
                )
            }
            (AggOp::Min(c) | AggOp::Max(c), Self::MinMaxF64(val, has, is_max)) => {
                update_mm!(
                    &batch.columns[c],
                    val,
                    has,
                    is_max,
                    extract_f64,
                    f64_min,
                    f64_max,
                    FlatF64 => |x| x
                )
            }
            (AggOp::Min(c) | AggOp::Max(c), Self::MinMaxBytes(vals, is_max, is_variant)) => {
                update_minmax_bytes(
                    &batch.columns[c],
                    sel,
                    group_ids,
                    vals,
                    *is_max,
                    *is_variant,
                )
            }
            (AggOp::ApproxCountDistinct(c_idx), Self::ApproxCountDistinct(dst)) => {
                let col = &batch.columns[c_idx];
                for i in 0..n {
                    let phys = sel.map_or(i, |s| s[i] as usize);
                    if !col_row_is_null(col, phys) {
                        let h = hash_col_row(col, phys, SKETCH_HASH_SEED);
                        dst[group_ids[i] as usize].insert_hash(h);
                    }
                }
            }
            (AggOp::ApproxQuantile { col: c_idx, .. }, Self::ApproxQuantile(dst, _)) => {
                let col = &batch.columns[c_idx];
                for i in 0..n {
                    let phys = sel.map_or(i, |s| s[i] as usize);
                    if !col_row_is_null(col, phys) {
                        dst[group_ids[i] as usize].update(col.slice_row_typed_scalar(phys));
                    }
                }
            }
            (AggOp::ApproxQuantileRel { col: c_idx, .. }, Self::ApproxQuantileRel(dst, _, _)) => {
                let col = &batch.columns[c_idx];
                let dec_scale = col_decimal_scale(col);
                for i in 0..n {
                    let phys = sel.map_or(i, |s| s[i] as usize);
                    if !col_row_is_null(col, phys)
                        && let Some(v) = extract_numeric_f64(col, phys, dec_scale)
                    {
                        dst[group_ids[i] as usize].update(v);
                    }
                }
            }
            (AggOp::Grouping(_) | AggOp::GroupingOrdered { .. }, Self::Grouping(_)) => {}
            _ => {}
        }
        Ok(())
    }
}

fn update_minmax_bytes(
    col: &ColumnVector<'_>,
    sel: Option<&[u32]>,
    group_ids: &[u32],
    dst: &mut [Option<Vec<u8>>],
    is_max: bool,
    is_variant: bool,
) {
    for (i, &gid) in group_ids.iter().enumerate() {
        let p = sel.map_or(i, |s| s[i] as usize);
        if col_row_is_null(col, p) {
            continue;
        }
        let g = gid as usize;
        if is_variant {
            if let Some(v) = extract_variant_framed(col, p)
                && dst[g]
                    .as_deref()
                    .is_none_or(|cur| better_bytes(&v, cur, is_max, true))
            {
                dst[g] = Some(v);
            }
        } else if let Some(b) = extract_bytes(col, p)
            && dst[g]
                .as_deref()
                .is_none_or(|cur| better_bytes(b, cur, is_max, false))
        {
            dst[g] = Some(b.to_vec());
        }
    }
}

const CS_HAS_BIT: u64 = 1u64 << 63;
const CS_COUNT_MASK: u64 = !CS_HAS_BIT;

/// Fused 16-byte AoS accumulator for `[CountStar, Sum(Float64)]` (1 cache line per group instead
/// of 3 separate `counts`/`sum`/`has` allocations, and lower RSS).
#[derive(Clone, Copy)]
#[repr(C)]
pub(super) struct CountSumF64 {
    pub(super) count_and_has: u64,
    pub(super) sum: f64,
}

impl CountSumF64 {
    #[inline]
    pub(super) fn into_chunk_cols(
        chunk: &[Self],
        sum_ty: LogicalType,
    ) -> (ColumnVector<'static>, ColumnVector<'static>) {
        let n = chunk.len();
        let mut cnts = Vec::with_capacity(n);
        let mut sums = Vec::with_capacity(n);
        let mut bm: Option<ValidityBitmap> = None;
        for (i, e) in chunk.iter().enumerate() {
            cnts.push((e.count_and_has & CS_COUNT_MASK) as i64);
            sums.push(e.sum);
            if (e.count_and_has & CS_HAS_BIT) == 0 {
                bm.get_or_insert_with(|| ValidityBitmap::all_valid(n))
                    .set_null(i);
            }
        }
        (
            ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(cnts)),
            ColumnVector::with_validity(sum_ty, ColumnData::FlatF64(sums), bm),
        )
    }
}

pub(super) struct GroupAggStates {
    pub(super) ops: Vec<AggOp>,
    pub(super) cols: Vec<GroupAggCol>,
    pub(super) fused_cs: Option<Vec<CountSumF64>>,
}

impl GroupAggStates {
    pub(super) fn new(ops: &[AggOp], input_schema: &[LogicalType]) -> Result<Self, EngineError> {
        let cols = ops
            .iter()
            .map(|&op| agg_state_kind(op, input_schema).map(GroupAggCol::new))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            ops: ops.to_vec(),
            cols,
            fused_cs: None,
        })
    }

    /// Creates grouped aggregate states, fusing `[CountStar, Sum(Float64)]` into a single
    /// 16-byte-per-group AoS buffer for 1-cache-line updates and lower peak memory.
    pub(super) fn new_grouped(
        ops: &[AggOp],
        input_schema: &[LogicalType],
    ) -> Result<Self, EngineError> {
        if ops.len() == 2
            && matches!(ops[0], AggOp::CountStar)
            && let AggOp::Sum(c_idx) = ops[1]
            && matches!(
                agg_state_kind(ops[1], input_schema)?,
                AggStateKind::SumAvgF64(false)
            )
        {
            let _ = c_idx;
            return Ok(Self {
                ops: ops.to_vec(),
                cols: Vec::new(),
                fused_cs: Some(Vec::new()),
            });
        }
        Self::new(ops, input_schema)
    }

    pub(super) fn from_kinds(ops: &[AggOp], kinds: &[AggStateKind]) -> Self {
        Self {
            ops: ops.to_vec(),
            cols: kinds.iter().copied().map(GroupAggCol::new).collect(),
            fused_cs: None,
        }
    }

    #[inline]
    pub(super) fn push_empty_group(&mut self) {
        if let Some(v) = &mut self.fused_cs {
            v.push(CountSumF64 {
                count_and_has: 0,
                sum: 0.0,
            });
            return;
        }
        for c in &mut self.cols {
            c.push_empty();
        }
    }

    pub(super) fn estimated_bytes(&self) -> usize {
        if let Some(v) = &self.fused_cs {
            return v.capacity() * core::mem::size_of::<CountSumF64>();
        }
        self.cols.iter().map(GroupAggCol::estimated_bytes).sum()
    }

    pub(super) fn into_partial_columns(self) -> Vec<ColumnVector<'static>> {
        if let Some(v) = self.fused_cs {
            let n = v.len();
            let (mut cnts, mut sums, mut has) = (
                Vec::with_capacity(n),
                Vec::with_capacity(n),
                Vec::with_capacity(n),
            );
            for e in v {
                cnts.push((e.count_and_has & CS_COUNT_MASK) as i64);
                sums.push(e.sum);
                has.push(u64::from((e.count_and_has & CS_HAS_BIT) != 0));
            }
            return alloc::vec![
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(cnts)),
                ColumnVector::new(LogicalType::Float64, ColumnData::FlatF64(sums)),
                ColumnVector::new(LogicalType::UInt64, ColumnData::FlatU64(has)),
            ];
        }
        let mut out = Vec::with_capacity(self.cols.len() * 2);
        for c in self.cols {
            c.into_partial_columns(&mut out);
        }
        out
    }

    /// Vectorized merge of columnar partial aggregate states into `group_ids`.
    pub(super) fn merge_partial_columns(
        &mut self,
        cols: &[ColumnVector<'_>],
        sel: Option<&[u32]>,
        group_ids: &[u32],
    ) -> Result<(), EngineError> {
        let (n, mut c_pos) = (group_ids.len(), 0usize);
        if let Some(dst) = &mut self.fused_cs {
            if let (
                ColumnData::FlatI64(cnts),
                ColumnData::FlatF64(sums),
                ColumnData::FlatU64(has),
            ) = (&cols[0].data, &cols[1].data, &cols[2].data)
            {
                let prefetch = dst.len() > 4096;
                const PD: usize = 32;
                let lim = dst.len();
                for i in 0..n {
                    if prefetch
                        && let Some(&pg) = group_ids.get(i + PD)
                        && (pg as usize) < lim
                    {
                        prefetch_write(&dst[pg as usize]);
                    }
                    let p = sel.map_or(i, |s| s[i] as usize);
                    let e = &mut dst[group_ids[i] as usize];
                    e.count_and_has = e.count_and_has.wrapping_add(cnts[p] as u64);
                    if has[p] > 0 {
                        e.count_and_has |= CS_HAS_BIT;
                        e.sum += sums[p];
                    }
                }
            }
            return Ok(());
        }
        macro_rules! merge_sum {
            ($var:ident, $sum:expr, $mark:expr, $add:expr, $update_mark:expr) => {{
                if let (ColumnData::$var(s), ColumnData::FlatU64(cnt)) =
                    (&cols[c_pos].data, &cols[c_pos + 1].data)
                {
                    for i in 0..n {
                        let p = sel.map_or(i, |s| s[i] as usize);
                        if cnt[p] > 0 {
                            let g = group_ids[i] as usize;
                            $sum[g] = ($add)($sum[g], s[p])?;
                            ($update_mark)(&mut $mark[g], cnt[p]);
                        }
                    }
                }
                c_pos += 2;
            }};
        }
        macro_rules! merge_mm {
            ($var:ident, $val:expr, $has:expr, $better:expr) => {{
                let col = &cols[c_pos];
                if let ColumnData::$var(src) = &col.data {
                    for i in 0..n {
                        let p = sel.map_or(i, |s| s[i] as usize);
                        if !col_row_is_null(col, p) {
                            let g = group_ids[i] as usize;
                            if $has[g] == 0 {
                                $has[g] = 1;
                                $val[g] = src[p];
                            } else {
                                $val[g] = ($better)($val[g], src[p]);
                            }
                        }
                    }
                }
                c_pos += 1;
            }};
        }
        macro_rules! merge_sketch {
            ($ty:ident, $dst:expr) => {{
                let col = &cols[c_pos];
                for i in 0..n {
                    let p = sel.map_or(i, |s| s[i] as usize);
                    if let Some(b) = extract_bytes(col, p)
                        && let Some(sk) = $ty::decode(b)
                    {
                        $dst[group_ids[i] as usize].merge(&sk);
                    }
                }
                c_pos += 1;
            }};
        }
        macro_rules! merge_i64_col {
            ($dst:expr, |$a:ident, $b:ident| $op:expr) => {{
                if let ColumnData::FlatI64(src) = &cols[c_pos].data {
                    for i in 0..n {
                        let ($a, $b) = (
                            &mut $dst[group_ids[i] as usize],
                            src[sel.map_or(i, |s| s[i] as usize)],
                        );
                        $op;
                    }
                }
                c_pos += 1;
            }};
        }
        for agg_col in &mut self.cols {
            match agg_col {
                GroupAggCol::Count(dst) => merge_i64_col!(dst, |a, b| *a += b),
                GroupAggCol::Grouping(dst) => merge_i64_col!(dst, |a, b| *a = b),
                GroupAggCol::ApproxCountDistinct(dst) => merge_sketch!(UltraLogLog, dst),
                GroupAggCol::ApproxQuantile(dst, _) => merge_sketch!(KllSketch, dst),
                GroupAggCol::ApproxQuantileRel(dst, _, _) => merge_sketch!(DdSketch, dst),
                GroupAggCol::SumI128(s, h) => {
                    merge_sum!(
                        FlatI128,
                        s,
                        h,
                        |a: i128, b| a.checked_add(b).ok_or(EngineError::Overflow),
                        |m: &mut u8, _| *m = 1
                    )
                }
                GroupAggCol::AvgI128(s, c, _) => {
                    merge_sum!(
                        FlatI128,
                        s,
                        c,
                        |a: i128, b| a.checked_add(b).ok_or(EngineError::Overflow),
                        |m: &mut u64, v| *m += v
                    )
                }
                GroupAggCol::SumF64(s, h) => {
                    merge_sum!(
                        FlatF64,
                        s,
                        h,
                        |a, b| Ok::<_, EngineError>(a + b),
                        |m: &mut u8, _| *m = 1
                    )
                }
                GroupAggCol::AvgF64(s, c) => {
                    merge_sum!(
                        FlatF64,
                        s,
                        c,
                        |a, b| Ok::<_, EngineError>(a + b),
                        |m: &mut u64, v| *m += v
                    )
                }
                GroupAggCol::SumAvgVariant(si, sf, cnt_d, _) => {
                    if let (
                        ColumnData::FlatI128(ai),
                        ColumnData::FlatF64(af),
                        ColumnData::FlatU64(cnt),
                    ) = (
                        &cols[c_pos].data,
                        &cols[c_pos + 1].data,
                        &cols[c_pos + 2].data,
                    ) {
                        for i in 0..n {
                            let p = sel.map_or(i, |s| s[i] as usize);
                            if cnt[p] > 0 {
                                let g = group_ids[i] as usize;
                                si[g] = si[g].checked_add(ai[p]).ok_or(EngineError::Overflow)?;
                                sf[g] += af[p];
                                cnt_d[g] += cnt[p];
                            }
                        }
                    }
                    c_pos += 3;
                }
                GroupAggCol::MinMaxI64(v, h, m) => {
                    merge_mm!(FlatI64, v, h, |a: i64, b| if *m {
                        a.max(b)
                    } else {
                        a.min(b)
                    })
                }
                GroupAggCol::MinMaxI128(v, h, m) => {
                    merge_mm!(FlatI128, v, h, |a: i128, b| if *m {
                        a.max(b)
                    } else {
                        a.min(b)
                    })
                }
                GroupAggCol::MinMaxF64(v, h, m) => merge_mm!(FlatF64, v, h, |a: f64, b| if *m {
                    f64_max(a, b)
                } else {
                    f64_min(a, b)
                }),
                GroupAggCol::MinMaxBytes(dst, is_max, is_var) => {
                    update_minmax_bytes(&cols[c_pos], sel, group_ids, dst, *is_max, *is_var);
                    c_pos += 1;
                }
            }
        }
        Ok(())
    }

    /// Vectorized update of all aggregates for a batch given pre-resolved `group_ids`.
    pub(super) fn update_batch(
        &mut self,
        batch: &VectorBatch<'_>,
        group_ids: &[u32],
    ) -> Result<(), EngineError> {
        let sel = batch.sel.as_deref();
        let n = group_ids.len();

        if let Some(dst) = &mut self.fused_cs {
            let AggOp::Sum(c_idx) = self.ops[1] else {
                unreachable!("fused_cs requires [CountStar, Sum(Float64)]");
            };
            let col = &batch.columns[c_idx];
            if sel.is_none()
                && col.is_fast_all_valid()
                && let ColumnData::FlatF64(vals) = &col.data
            {
                if dst.len() > 4096 {
                    const PREFETCH_DIST: usize = 32;
                    let lim = dst.len();
                    let main_n = n.saturating_sub(PREFETCH_DIST);
                    for i in 0..main_n {
                        let pg = group_ids[i + PREFETCH_DIST] as usize;
                        if pg < lim {
                            prefetch_write(&dst[pg]);
                        }
                        let e = &mut dst[group_ids[i] as usize];
                        e.count_and_has = (e.count_and_has + 1) | CS_HAS_BIT;
                        e.sum += vals[i];
                    }
                    for i in main_n..n {
                        let e = &mut dst[group_ids[i] as usize];
                        e.count_and_has = (e.count_and_has + 1) | CS_HAS_BIT;
                        e.sum += vals[i];
                    }
                } else {
                    for i in 0..n {
                        let e = &mut dst[group_ids[i] as usize];
                        e.count_and_has = (e.count_and_has + 1) | CS_HAS_BIT;
                        e.sum += vals[i];
                    }
                }
                return Ok(());
            }
            for i in 0..n {
                let phys = sel.map_or(i, |s| s[i] as usize);
                let e = &mut dst[group_ids[i] as usize];
                e.count_and_has += 1;
                if !col_row_is_null(col, phys)
                    && let Some(v) = extract_f64(col, phys)
                {
                    e.count_and_has |= CS_HAS_BIT;
                    e.sum += v;
                }
            }
            return Ok(());
        }

        for (&op, agg_col) in self.ops.iter().zip(self.cols.iter_mut()) {
            agg_col.update_op(op, batch, sel, group_ids)?;
        }
        Ok(())
    }
}
