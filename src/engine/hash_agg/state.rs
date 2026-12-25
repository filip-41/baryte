//! Aggregate accumulator state types, vectorized per-group updates, and scalar extractors.

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::ir::AggOp;
use crate::model::columnar::hash::hash_col_row;
use crate::model::columnar::{
    BufferBackingList, ColumnData, ColumnVector, LogicalType, ScalarValue, StringView,
    VARIANT_EMPTY_METADATA, ValidityBitmap, VariantColumn, VectorBatch, decode_variant_framed,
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

#[derive(Debug, Clone)]
pub(super) enum AggValueState {
    Count(i64),
    SumAvgI128(i128, u64, bool, i8),
    SumAvgF64(f64, u64, bool),
    SumAvgVariant(i128, f64, u64, bool),
    MinMaxInt(Option<i128>, bool),
    MinMaxF64(Option<f64>, bool),
    MinMaxBytes(Option<Vec<u8>>, bool, bool),
    ApproxCountDistinct(UltraLogLog),
    ApproxQuantile(KllSketch, f64),
    ApproxQuantileRel(DdSketch, f64),
    Grouping(i64),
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
            match unwrap_dict_type(&input_schema[col]) {
                LogicalType::Int32
                | LogicalType::Int64
                | LogicalType::UInt64
                | LogicalType::Float64
                | LogicalType::Decimal { .. }
                | LogicalType::Variant => Ok(AggStateKind::ApproxQuantileRel(
                    q.to_bits(),
                    alpha.to_bits(),
                )),
                _ => Err(EngineError::TypeMismatch(
                    "APPROX_QUANTILE_REL requires a numeric column",
                )),
            }
        }
        AggOp::CountDistinct(_) | AggOp::SumDistinct(_) | AggOp::AvgDistinct(_) => Err(
            EngineError::InvalidPlan("distinct aggregates must execute via aggregate_batches"),
        ),
        AggOp::Grouping(_) => Ok(AggStateKind::Grouping),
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
pub(super) fn frame_variant_parts(metadata: &[u8], raw_value: &[u8], out: &mut Vec<u8>) {
    let meta = if metadata.is_empty() {
        &VARIANT_EMPTY_METADATA[..]
    } else {
        metadata
    };
    out.clear();
    out.reserve(4 + meta.len() + raw_value.len());
    out.extend_from_slice(&(meta.len() as u32).to_le_bytes());
    out.extend_from_slice(meta);
    out.extend_from_slice(raw_value);
}

#[inline]
pub(super) fn extract_variant_framed(col: &ColumnVector<'_>, row: usize) -> Option<Vec<u8>> {
    match &col.data {
        ColumnData::Variant(vc) => {
            let mut out = Vec::new();
            frame_variant_parts(vc.meta_for_row(row), vc.raw_value(row), &mut out);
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
            vc.metadata.push_row_meta(i, &VARIANT_EMPTY_METADATA);
            vc.values.push(VariantColumn::null_view());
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

impl AggValueState {
    pub(super) fn empty(kind: AggStateKind) -> Self {
        match kind {
            AggStateKind::Count => Self::Count(0),
            AggStateKind::SumAvgI128(a, scale) => Self::SumAvgI128(0, 0, a, scale),
            AggStateKind::SumAvgF64(a) => Self::SumAvgF64(0.0, 0, a),
            AggStateKind::SumAvgVariant(a) => Self::SumAvgVariant(0, 0.0, 0, a),
            AggStateKind::MinMaxI64(m) | AggStateKind::MinMaxI128(m) => Self::MinMaxInt(None, m),
            AggStateKind::MinMaxF64(m) => Self::MinMaxF64(None, m),
            AggStateKind::MinMaxBytes(m, v) => Self::MinMaxBytes(None, m, v),
            AggStateKind::ApproxCountDistinct => Self::ApproxCountDistinct(UltraLogLog::new()),
            AggStateKind::ApproxQuantile(q_bits) => Self::ApproxQuantile(
                KllSketch::new(KLL_DEFAULT_K, SKETCH_HASH_SEED),
                f64::from_bits(q_bits),
            ),
            AggStateKind::ApproxQuantileRel(q_bits, a_bits) => Self::ApproxQuantileRel(
                DdSketch::new(f64::from_bits(a_bits)),
                f64::from_bits(q_bits),
            ),
            AggStateKind::Grouping => Self::Grouping(0),
        }
    }

    pub(super) fn merge(&mut self, other: &Self) {
        match (self, other) {
            (Self::Count(a), Self::Count(b)) => *a += *b,
            (Self::SumAvgI128(sa, ca, _, _), Self::SumAvgI128(sb, cb, _, _)) if *cb > 0 => {
                *sa = sa.wrapping_add(*sb);
                *ca += *cb;
            }
            (Self::SumAvgF64(sa, ca, _), Self::SumAvgF64(sb, cb, _)) if *cb > 0 => {
                *sa += *sb;
                *ca += *cb;
            }
            (Self::SumAvgVariant(ia, fa, ca, _), Self::SumAvgVariant(ib, fb, cb, _)) if *cb > 0 => {
                *ia = ia.wrapping_add(*ib);
                *fa += *fb;
                *ca += *cb;
            }
            (Self::MinMaxInt(a, m), Self::MinMaxInt(Some(b), _)) => {
                *a = Some(a.map_or(*b, |x| if *m { x.max(*b) } else { x.min(*b) }));
            }
            (Self::MinMaxF64(a, m), Self::MinMaxF64(Some(b), _)) => {
                *a = Some(a.map_or(*b, |x| if *m { f64_max(x, *b) } else { f64_min(x, *b) }));
            }
            (Self::MinMaxBytes(a, m, v), Self::MinMaxBytes(Some(b), _, _))
                if a.as_deref().is_none_or(|cur| better_bytes(b, cur, *m, *v)) =>
            {
                *a = Some(b.clone());
            }
            (Self::ApproxCountDistinct(a), Self::ApproxCountDistinct(b)) => a.merge(b),
            (Self::ApproxQuantile(a, _), Self::ApproxQuantile(b, _)) => a.merge(b),
            (Self::ApproxQuantileRel(a, _), Self::ApproxQuantileRel(b, _)) => a.merge(b),
            _ => {}
        }
    }

    pub(super) fn to_scalar(&self, out_ty: &LogicalType) -> ScalarValue {
        match self {
            Self::Count(c) | Self::Grouping(c) => ScalarValue::Int64(*c),
            Self::ApproxCountDistinct(ull) => ScalarValue::Int64(ull.estimate_i64()),
            Self::ApproxQuantile(kll, q) => kll.quantile(*q).unwrap_or(ScalarValue::Null),
            Self::ApproxQuantileRel(dd, q) => dd
                .quantile(*q)
                .map_or(ScalarValue::Null, ScalarValue::Float64),
            Self::SumAvgI128(_, 0, _, _)
            | Self::SumAvgF64(_, 0, _)
            | Self::SumAvgVariant(_, _, 0, _)
            | Self::MinMaxInt(None, _)
            | Self::MinMaxF64(None, _)
            | Self::MinMaxBytes(None, _, _) => ScalarValue::Null,
            Self::SumAvgI128(s, c, true, scale) => {
                ScalarValue::Float64(decimal_to_f64(*s, *scale) / *c as f64)
            }
            Self::SumAvgI128(s, _, false, _) => ScalarValue::Int128(*s),
            Self::SumAvgF64(s, c, is_avg) => {
                ScalarValue::Float64(if *is_avg { *s / *c as f64 } else { *s })
            }
            Self::SumAvgVariant(i, f, c, is_avg) => {
                let s = (*i as f64) + *f;
                ScalarValue::Float64(if *is_avg { s / *c as f64 } else { s })
            }
            Self::MinMaxInt(Some(v), _) => match unwrap_dict_type(out_ty) {
                LogicalType::Bool => ScalarValue::Bool(*v != 0),
                LogicalType::Int32
                | LogicalType::Date32
                | LogicalType::Decimal {
                    precision: 0..=9, ..
                } => ScalarValue::Int32(*v as i32),
                LogicalType::Int64
                | LogicalType::Timestamp64 { .. }
                | LogicalType::Decimal {
                    precision: 10..=18, ..
                } => ScalarValue::Int64(*v as i64),
                LogicalType::UInt64 => ScalarValue::UInt64(*v as u64),
                _ => ScalarValue::Int128(*v),
            },
            Self::MinMaxF64(Some(v), _) => ScalarValue::Float64(*v),
            Self::MinMaxBytes(Some(b), _, true) => ScalarValue::Variant(b.clone()),
            Self::MinMaxBytes(Some(b), _, false) if matches!(out_ty, LogicalType::Binary) => {
                ScalarValue::Binary(b.clone())
            }
            Self::MinMaxBytes(Some(b), _, false) => {
                ScalarValue::Utf8(alloc::string::String::from_utf8_lossy(b).into_owned())
            }
        }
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

fn avg_col_from_iter(len: usize, items: impl Iterator<Item = (f64, u64)>) -> ColumnVector<'static> {
    let (mut out, mut bm, mut any_null) = (
        Vec::with_capacity(len),
        ValidityBitmap::all_valid(len),
        false,
    );
    for (i, (sum, c)) in items.enumerate() {
        if c == 0 {
            bm.set_null(i);
            any_null = true;
            out.push(0.0);
        } else {
            out.push(sum / c as f64);
        }
    }
    ColumnVector::with_validity(
        LogicalType::Float64,
        ColumnData::FlatF64(out),
        any_null.then_some(bm),
    )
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
        fn encode_blobs(
            n: usize,
            mut fill: impl FnMut(usize, &mut Vec<u8>),
        ) -> ColumnVector<'static> {
            let (mut views, mut buffers, mut arena, mut tmp) = (
                Vec::with_capacity(n),
                BufferBackingList::Empty,
                Vec::new(),
                Vec::new(),
            );
            for i in 0..n {
                tmp.clear();
                fill(i, &mut tmp);
                views.push(
                    append_arena_view(&tmp, &mut arena, &mut buffers, None)
                        .expect("sketch partial arena exceeded u32::MAX"),
                );
            }
            let _ = flush_arena_chunk(&mut arena, &mut buffers, None);
            ColumnVector::new(
                LogicalType::Binary,
                ColumnData::StringView { views, buffers },
            )
        }
        match self {
            Self::Count(v) | Self::Grouping(v) => out.push(ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64(v),
            )),
            Self::SumI128(s, h) => {
                out.push(ColumnVector::new(dec38, ColumnData::FlatI128(s)));
                out.push(u64_col(h.into_iter().map(u64::from).collect()));
            }
            Self::AvgI128(s, c, _) => {
                out.push(ColumnVector::new(dec38, ColumnData::FlatI128(s)));
                out.push(u64_col(c));
            }
            Self::SumF64(s, h) => {
                out.push(ColumnVector::new(
                    LogicalType::Float64,
                    ColumnData::FlatF64(s),
                ));
                out.push(u64_col(h.into_iter().map(u64::from).collect()));
            }
            Self::AvgF64(s, c) => {
                out.push(ColumnVector::new(
                    LogicalType::Float64,
                    ColumnData::FlatF64(s),
                ));
                out.push(u64_col(c));
            }
            Self::SumAvgVariant(i, f, c, _) => {
                out.push(ColumnVector::new(dec38, ColumnData::FlatI128(i)));
                out.push(ColumnVector::new(
                    LogicalType::Float64,
                    ColumnData::FlatF64(f),
                ));
                out.push(u64_col(c));
            }
            Self::MinMaxI64(v, h, _) => out.push(ColumnVector::with_validity(
                LogicalType::Int64,
                ColumnData::FlatI64(v),
                has_vec_to_bitmap(&h),
            )),
            Self::MinMaxI128(v, h, _) => out.push(ColumnVector::with_validity(
                dec38,
                ColumnData::FlatI128(v),
                has_vec_to_bitmap(&h),
            )),
            Self::MinMaxF64(v, h, _) => out.push(ColumnVector::with_validity(
                LogicalType::Float64,
                ColumnData::FlatF64(v),
                has_vec_to_bitmap(&h),
            )),
            Self::MinMaxBytes(v, _, true) => out.push(build_variant_column_from_framed(v)),
            Self::MinMaxBytes(v, _, false) => {
                out.push(Self::MinMaxBytes(v, false, false).into_column(LogicalType::Binary));
            }
            Self::ApproxCountDistinct(v) => {
                out.push(encode_blobs(v.len(), |i, buf| v[i].encode(buf)));
            }
            Self::ApproxQuantile(v, _) => {
                out.push(encode_blobs(v.len(), |i, buf| v[i].encode(buf)));
            }
            Self::ApproxQuantileRel(v, _, _) => {
                out.push(encode_blobs(v.len(), |i, buf| v[i].encode(buf)));
            }
        }
    }

    pub(super) fn into_column(self, out_ty: LogicalType) -> ColumnVector<'static> {
        macro_rules! flat_valid {
            ($var:ident, $val:expr, $has:expr) => {
                ColumnVector::with_validity(
                    out_ty,
                    ColumnData::$var($val),
                    has_vec_to_bitmap(&$has),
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
                let n = v.len();
                let (mut out, mut bm, mut any_null) =
                    (Vec::with_capacity(n), ValidityBitmap::all_valid(n), false);
                for (i, sk) in v.iter().enumerate() {
                    match sk.quantile(q) {
                        Some(val) => out.push(val),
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
            Self::SumI128(s, h) => flat_valid!(FlatI128, s, h),
            Self::MinMaxI128(s, h, _) => {
                let bm = has_vec_to_bitmap(&h);
                let data = if matches!(unwrap_dict_type(&out_ty), LogicalType::UInt64) {
                    ColumnData::FlatU64(s.into_iter().map(|v| v as u64).collect())
                } else {
                    ColumnData::FlatI128(s)
                };
                ColumnVector::with_validity(out_ty, data, bm)
            }
            Self::SumF64(s, h) | Self::MinMaxF64(s, h, _) => flat_valid!(FlatF64, s, h),
            Self::MinMaxI64(val, has, _) => {
                let bm = has_vec_to_bitmap(&has);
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
            Self::AvgI128(s, c, scale) => avg_col_from_iter(
                s.len(),
                s.iter()
                    .zip(&c)
                    .map(|(&s, &c)| (decimal_to_f64(s, scale), c)),
            ),
            Self::AvgF64(s, c) => {
                avg_col_from_iter(s.len(), s.iter().zip(&c).map(|(&s, &c)| (s, c)))
            }
            Self::SumAvgVariant(int_sum, f64_sum, cnt, true) => avg_col_from_iter(
                cnt.len(),
                int_sum
                    .iter()
                    .zip(&f64_sum)
                    .zip(&cnt)
                    .map(|((&i, &f), &c)| ((i as f64) + f, c)),
            ),
            Self::SumAvgVariant(int_sum, f64_sum, cnt, false) => {
                let out: Vec<f64> = int_sum
                    .into_iter()
                    .zip(f64_sum)
                    .map(|(i, f)| (i as f64) + f)
                    .collect();
                let bm = (!cnt.iter().all(|&c| c > 0)).then(|| {
                    let mut bm = ValidityBitmap::with_capacity(cnt.len());
                    for &c in &cnt {
                        bm.push(c > 0);
                    }
                    bm
                });
                ColumnVector::with_validity(LogicalType::Float64, ColumnData::FlatF64(out), bm)
            }
            Self::MinMaxBytes(v, _, true) => build_variant_column_from_framed(v),
            Self::MinMaxBytes(v, _, false) => {
                let n = v.len();
                let (mut views, mut buffers, mut bm, mut any_null, mut arena) = (
                    Vec::with_capacity(n),
                    BufferBackingList::Empty,
                    ValidityBitmap::all_valid(n),
                    false,
                    Vec::new(),
                );
                for (i, item) in v.into_iter().enumerate() {
                    match item {
                        None => {
                            bm.set_null(i);
                            any_null = true;
                            views.push(StringView::EMPTY);
                        }
                        Some(b) => views.push(
                            append_arena_view(&b, &mut arena, &mut buffers, None)
                                .expect("bytes aggregate arena exceeded u32::MAX"),
                        ),
                    }
                }
                let _ = flush_arena_chunk(&mut arena, &mut buffers, None);
                ColumnVector::with_validity(
                    out_ty,
                    ColumnData::StringView { views, buffers },
                    any_null.then_some(bm),
                )
            }
        }
    }
}

fn has_vec_to_bitmap(has: &[u8]) -> Option<ValidityBitmap> {
    if has.iter().all(|&h| h != 0) {
        return None;
    }
    let mut bm = ValidityBitmap::with_capacity(has.len());
    for &h in has {
        bm.push(h != 0);
    }
    Some(bm)
}

pub(super) struct GroupAggStates {
    ops: Vec<AggOp>,
    pub(super) cols: Vec<GroupAggCol>,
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
        })
    }

    pub(super) fn from_kinds(ops: &[AggOp], kinds: &[AggStateKind]) -> Self {
        Self {
            ops: ops.to_vec(),
            cols: kinds.iter().copied().map(GroupAggCol::new).collect(),
        }
    }

    #[inline]
    pub(super) fn push_empty_group(&mut self) {
        for c in &mut self.cols {
            c.push_empty();
        }
    }

    pub(super) fn estimated_bytes(&self) -> usize {
        self.cols.iter().map(GroupAggCol::estimated_bytes).sum()
    }

    pub(super) fn into_partial_columns(self) -> Vec<ColumnVector<'static>> {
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
    ) {
        let (n, mut c_pos) = (group_ids.len(), 0usize);
        macro_rules! merge_sum {
            ($var:ident, $sum:expr, $mark:expr, $add:expr, $update_mark:expr) => {{
                if let (ColumnData::$var(s), ColumnData::FlatU64(cnt)) =
                    (&cols[c_pos].data, &cols[c_pos + 1].data)
                {
                    for i in 0..n {
                        let p = sel.map_or(i, |s| s[i] as usize);
                        if cnt[p] > 0 {
                            let g = group_ids[i] as usize;
                            $sum[g] = ($add)($sum[g], s[p]);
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
        for agg_col in &mut self.cols {
            match agg_col {
                GroupAggCol::Count(dst) => {
                    if let ColumnData::FlatI64(src) = &cols[c_pos].data {
                        for i in 0..n {
                            dst[group_ids[i] as usize] += src[sel.map_or(i, |s| s[i] as usize)];
                        }
                    }
                    c_pos += 1;
                }
                GroupAggCol::Grouping(dst) => {
                    if let ColumnData::FlatI64(src) = &cols[c_pos].data {
                        for i in 0..n {
                            dst[group_ids[i] as usize] = src[sel.map_or(i, |s| s[i] as usize)];
                        }
                    }
                    c_pos += 1;
                }
                GroupAggCol::ApproxCountDistinct(dst) => {
                    let col = &cols[c_pos];
                    for i in 0..n {
                        let p = sel.map_or(i, |s| s[i] as usize);
                        if let Some(b) = extract_bytes(col, p)
                            && let Some(sk) = UltraLogLog::decode(b)
                        {
                            dst[group_ids[i] as usize].merge(&sk);
                        }
                    }
                    c_pos += 1;
                }
                GroupAggCol::ApproxQuantile(dst, _) => {
                    let col = &cols[c_pos];
                    for i in 0..n {
                        let p = sel.map_or(i, |s| s[i] as usize);
                        if let Some(b) = extract_bytes(col, p)
                            && let Some(sk) = KllSketch::decode(b)
                        {
                            dst[group_ids[i] as usize].merge(&sk);
                        }
                    }
                    c_pos += 1;
                }
                GroupAggCol::ApproxQuantileRel(dst, _, _) => {
                    let col = &cols[c_pos];
                    for i in 0..n {
                        let p = sel.map_or(i, |s| s[i] as usize);
                        if let Some(b) = extract_bytes(col, p)
                            && let Some(sk) = DdSketch::decode(b)
                        {
                            dst[group_ids[i] as usize].merge(&sk);
                        }
                    }
                    c_pos += 1;
                }
                GroupAggCol::SumI128(s, h) => {
                    merge_sum!(FlatI128, s, h, i128::wrapping_add, |m: &mut u8, _| *m = 1)
                }
                GroupAggCol::AvgI128(s, c, _) => {
                    merge_sum!(FlatI128, s, c, i128::wrapping_add, |m: &mut u64, v| *m += v)
                }
                GroupAggCol::SumF64(s, h) => {
                    merge_sum!(FlatF64, s, h, |a, b| a + b, |m: &mut u8, _| *m = 1)
                }
                GroupAggCol::AvgF64(s, c) => {
                    merge_sum!(FlatF64, s, c, |a, b| a + b, |m: &mut u64, v| *m += v)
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
                                si[g] = si[g].wrapping_add(ai[p]);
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
                    let col = &cols[c_pos];
                    for i in 0..n {
                        let p = sel.map_or(i, |s| s[i] as usize);
                        if col_row_is_null(col, p) {
                            continue;
                        }
                        let g = group_ids[i] as usize;
                        if *is_var {
                            if let Some(v) = extract_variant_framed(col, p)
                                && dst[g]
                                    .as_deref()
                                    .is_none_or(|cur| better_bytes(&v, cur, *is_max, true))
                            {
                                dst[g] = Some(v);
                            }
                        } else if let Some(b) = extract_bytes(col, p)
                            && dst[g]
                                .as_deref()
                                .is_none_or(|cur| better_bytes(b, cur, *is_max, false))
                        {
                            dst[g] = Some(b.to_vec());
                        }
                    }
                    c_pos += 1;
                }
            }
        }
    }

    /// Vectorized update of all aggregates for a batch given pre-resolved `group_ids`.
    pub(super) fn update_batch(&mut self, batch: &VectorBatch<'_>, group_ids: &[u32]) {
        let sel = batch.sel.as_deref();
        let n = group_ids.len();

        // Fused fast path for `[CountStar, Sum(Float64)]` (single pass over `group_ids`).
        if sel.is_none()
            && self.ops.len() == 2
            && matches!(self.ops[0], AggOp::CountStar)
            && let AggOp::Sum(c_idx) = self.ops[1]
            && batch.columns[c_idx].is_fast_all_valid()
            && let ColumnData::FlatF64(vals) = &batch.columns[c_idx].data
        {
            let (first, rest) = self.cols.split_at_mut(1);
            if let (GroupAggCol::Count(counts), GroupAggCol::SumF64(sum, has)) =
                (&mut first[0], &mut rest[0])
            {
                for i in 0..n {
                    let g = group_ids[i] as usize;
                    counts[g] += 1;
                    sum[g] += vals[i];
                    has[g] = 1;
                }
                return;
            }
        }

        macro_rules! update_sum_avg {
            ($col:expr, $sum:expr, $mark:expr, $is_cnt:expr, $add:expr, $extract:expr, $($flat_var:ident => $conv:expr),+) => {{
                if sel.is_none() && $col.is_fast_all_valid() {
                    match &$col.data {
                        $(ColumnData::$flat_var(vals) => {
                            for i in 0..n {
                                let g = group_ids[i] as usize;
                                $sum[g] = ($add)($sum[g], ($conv)(vals[i]));
                                if $is_cnt { $mark[g] += 1; } else { $mark[g] = 1; }
                            }
                            continue;
                        })+
                        _ => {}
                    }
                }
                for i in 0..n {
                    let phys = sel.map_or(i, |s| s[i] as usize);
                    if !col_row_is_null($col, phys) && let Some(v) = ($extract)($col, phys) {
                        let g = group_ids[i] as usize;
                        $sum[g] = ($add)($sum[g], v);
                        if $is_cnt { $mark[g] += 1; } else { $mark[g] = 1; }
                    }
                }
            }};
        }

        macro_rules! update_mm {
            ($col:expr, $val:expr, $has:expr, $is_max:expr, $extract:expr, $min_fn:expr, $max_fn:expr $(, $($flat_var:ident => $conv:expr),+)?) => {{
                macro_rules! run_op {
                    ($op:expr) => {
                        let op_fn = $op;
                        $(
                            if sel.is_none() && $col.is_fast_all_valid() {
                                match &$col.data {
                                    $(ColumnData::$flat_var(vals) => {
                                        for i in 0..n {
                                            let g = group_ids[i] as usize;
                                            let v = ($conv)(vals[i]);
                                            $val[g] = if $has[g] == 0 { $has[g] = 1; v } else { op_fn($val[g], v) };
                                        }
                                        continue;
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

        for (op, agg_col) in self.ops.iter().zip(self.cols.iter_mut()) {
            match (*op, agg_col) {
                (AggOp::CountStar, GroupAggCol::Count(counts)) => {
                    for &gid in group_ids {
                        counts[gid as usize] += 1;
                    }
                }
                (AggOp::Count(c_idx), GroupAggCol::Count(counts)) => {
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
                (AggOp::Sum(c), GroupAggCol::SumI128(sum, has)) => {
                    update_sum_avg!(&batch.columns[c], sum, has, false, i128::wrapping_add, extract_i128, FlatI128 => |x| x, FlatI64 => i128::from, FlatU64 => i128::from, FlatI32 => i128::from)
                }
                (AggOp::Avg(c), GroupAggCol::AvgI128(sum, cnt, _)) => {
                    update_sum_avg!(&batch.columns[c], sum, cnt, true, i128::wrapping_add, extract_i128, FlatI128 => |x| x, FlatI64 => i128::from, FlatU64 => i128::from, FlatI32 => i128::from)
                }
                (AggOp::Sum(c), GroupAggCol::SumF64(sum, has)) => {
                    update_sum_avg!(&batch.columns[c], sum, has, false, |a, b| a + b, extract_f64, FlatF64 => |x| x)
                }
                (AggOp::Avg(c), GroupAggCol::AvgF64(sum, cnt)) => {
                    update_sum_avg!(&batch.columns[c], sum, cnt, true, |a, b| a + b, extract_f64, FlatF64 => |x| x)
                }
                (
                    AggOp::Sum(c) | AggOp::Avg(c),
                    GroupAggCol::SumAvgVariant(int_sum, f64_sum, cnt, _),
                ) => {
                    let col = &batch.columns[c];
                    for i in 0..n {
                        let phys = sel.map_or(i, |s| s[i] as usize);
                        if !col_row_is_null(col, phys)
                            && let Some(num) = extract_variant_num(col, phys)
                        {
                            let g = group_ids[i] as usize;
                            match num {
                                VariantNum::Int(v) => {
                                    int_sum[g] = int_sum[g].wrapping_add(i128::from(v))
                                }
                                VariantNum::Float(v) => f64_sum[g] += v,
                            }
                            cnt[g] += 1;
                        }
                    }
                }
                (AggOp::Min(c) | AggOp::Max(c), GroupAggCol::MinMaxI64(val, has, is_max)) => {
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
                (AggOp::Min(c) | AggOp::Max(c), GroupAggCol::MinMaxI128(val, has, is_max)) => {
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
                (AggOp::Min(c) | AggOp::Max(c), GroupAggCol::MinMaxF64(val, has, is_max)) => {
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
                (
                    AggOp::Min(c) | AggOp::Max(c),
                    GroupAggCol::MinMaxBytes(vals, is_max, is_variant),
                ) => {
                    let col = &batch.columns[c];
                    for i in 0..n {
                        let phys = sel.map_or(i, |s| s[i] as usize);
                        if col_row_is_null(col, phys) {
                            continue;
                        }
                        let g = group_ids[i] as usize;
                        if *is_variant {
                            if let Some(v) = extract_variant_framed(col, phys)
                                && vals[g]
                                    .as_deref()
                                    .is_none_or(|cur| better_bytes(&v, cur, *is_max, true))
                            {
                                vals[g] = Some(v);
                            }
                        } else if let Some(b) = extract_bytes(col, phys)
                            && vals[g]
                                .as_deref()
                                .is_none_or(|cur| better_bytes(b, cur, *is_max, false))
                        {
                            vals[g] = Some(b.to_vec());
                        }
                    }
                }
                (AggOp::ApproxCountDistinct(c_idx), GroupAggCol::ApproxCountDistinct(dst)) => {
                    let col = &batch.columns[c_idx];
                    for i in 0..n {
                        let phys = sel.map_or(i, |s| s[i] as usize);
                        if !col_row_is_null(col, phys) {
                            let h = hash_col_row(col, phys, SKETCH_HASH_SEED);
                            dst[group_ids[i] as usize].insert_hash(h);
                        }
                    }
                }
                (AggOp::ApproxQuantile { col: c_idx, .. }, GroupAggCol::ApproxQuantile(dst, _)) => {
                    let col = &batch.columns[c_idx];
                    for i in 0..n {
                        let phys = sel.map_or(i, |s| s[i] as usize);
                        if !col_row_is_null(col, phys) {
                            dst[group_ids[i] as usize].update(col.slice_row_typed_scalar(phys));
                        }
                    }
                }
                (
                    AggOp::ApproxQuantileRel { col: c_idx, .. },
                    GroupAggCol::ApproxQuantileRel(dst, _, _),
                ) => {
                    let col = &batch.columns[c_idx];
                    let dec_scale = match unwrap_dict_type(&col.logical_type) {
                        LogicalType::Decimal { scale, .. } => Some(scale),
                        _ => None,
                    };
                    for i in 0..n {
                        let phys = sel.map_or(i, |s| s[i] as usize);
                        if !col_row_is_null(col, phys) {
                            let v_opt = if let Some(sc) = dec_scale {
                                extract_i128(col, phys).map(|x| decimal_to_f64(x, sc))
                            } else {
                                extract_f64(col, phys)
                            };
                            if let Some(v) = v_opt {
                                dst[group_ids[i] as usize].update(v);
                            }
                        }
                    }
                }
                (AggOp::Grouping(_), GroupAggCol::Grouping(_)) => {}
                _ => {}
            }
        }
    }
}
