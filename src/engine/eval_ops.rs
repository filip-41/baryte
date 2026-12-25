//! Shared numeric, decimal, temporal, and Parquet VARIANT v1 extraction and comparison helpers
//! unified across `filter`, `sort`, `hash_agg`, `window`, and `vm`.

use core::cmp::Ordering;

use crate::ir::{CmpMode, SortKey};
use crate::model::columnar::hash::{f64_to_minmax_u64, f64_to_sortable_u64, hash_col_row, mix64};
use crate::model::columnar::{
    ColumnData, ColumnVector, LogicalType, ScalarValue, VariantRef, VectorBatch,
    cmp_decimal_vs_f64, cmp_decimal128_exact, decode_variant_framed, timestamp_to_nanos,
};

/// Computes a 64-bit combined hash across `cols` at physical row `row` of `batch`.
#[inline]
pub(crate) fn hash_batch_key_cols(
    batch: &VectorBatch<'_>,
    row: usize,
    cols: &[usize],
    seed: u64,
) -> u64 {
    if cols.len() == 1 {
        return hash_col_row(&batch.columns[cols[0]], row, seed);
    }
    let mut h = seed;
    for &c in cols {
        let vh = hash_col_row(&batch.columns[c], row, seed);
        h = mix64(h ^ vh.wrapping_add(0x9e37_79b9_7f4a_7c15));
    }
    h
}

/// Numeric value extracted from a Parquet VARIANT v1 payload for exact/float aggregation.
#[derive(Debug, Clone, Copy)]
pub(crate) enum VariantNum {
    /// Exact integer value (`Int8`/`Int16`/`Int32`/`Int64`/`Decimal*(scale == 0)` fitting in `i64`).
    Int(i64),
    /// IEEE-754 floating-point or scaled decimal value.
    Float(f64),
}

/// Converts a scaled 128-bit decimal (`unscaled * 10^-scale`) to `f64`.
#[inline]
#[must_use]
pub(crate) fn decimal_to_f64(unscaled: i128, scale: i8) -> f64 {
    decimal_to_f64_wide(unscaled, i32::from(scale))
}

/// Converts a scaled 128-bit decimal with arbitrary `i32` scale to `f64`, stepping in chunks
/// of `<= 300` so `|scale| > 308` avoids premature `10^scale` overflow/underflow to `NaN`/`0.0`.
#[inline]
#[must_use]
pub(crate) fn decimal_to_f64_wide(unscaled: i128, scale: i32) -> f64 {
    if unscaled == 0 {
        return 0.0;
    }
    if scale == 0 {
        return unscaled as f64;
    }
    let (mut val, mut rem) = (unscaled as f64, scale.unsigned_abs());
    while rem > 0 {
        let mut exp = rem.min(300);
        let (mut factor, mut base) = (1.0f64, 10.0f64);
        while exp > 0 {
            if (exp & 1) != 0 {
                factor *= base;
            }
            base *= base;
            exp >>= 1;
        }
        if scale > 0 {
            val /= factor;
            if val == 0.0 {
                return 0.0;
            }
        } else {
            val *= factor;
            if !val.is_finite() {
                return val;
            }
        }
        rem -= rem.min(300);
    }
    val
}

/// DuckDB `Sql3vl` `MIN` for `f64` (`-inf < finite < +inf < NaN`, `-0.0 == +0.0`).
#[inline(always)]
#[must_use]
pub(crate) fn f64_min(a: f64, b: f64) -> f64 {
    if f64_to_minmax_u64(b) < f64_to_minmax_u64(a) {
        b
    } else {
        a
    }
}

/// DuckDB `Sql3vl` `MAX` for `f64` (`-inf < finite < +inf < NaN`, `-0.0 == +0.0`).
#[inline(always)]
#[must_use]
pub(crate) fn f64_max(a: f64, b: f64) -> f64 {
    if f64_to_minmax_u64(b) > f64_to_minmax_u64(a) {
        b
    } else {
        a
    }
}

#[inline(always)]
fn unwrap_dict<'a>(mut col: &'a ColumnVector<'a>, mut row: usize) -> (&'a ColumnVector<'a>, usize) {
    while let ColumnData::Dictionary { keys, values } = &col.data {
        row = keys.get(row);
        col = values;
    }
    (col, row)
}

#[inline]
pub(crate) fn decode_variant_num(v: VariantRef<'_>) -> Option<VariantNum> {
    let i128_num = |x: i128| i64::try_from(x).map_or(VariantNum::Float(x as f64), VariantNum::Int);
    match v {
        VariantRef::Int8(x) => Some(VariantNum::Int(i64::from(x))),
        VariantRef::Int16(x) => Some(VariantNum::Int(i64::from(x))),
        VariantRef::Int32(x) | VariantRef::Decimal4 { value: x, scale: 0 } => {
            Some(VariantNum::Int(i64::from(x)))
        }
        VariantRef::Int64(x) | VariantRef::Decimal8 { value: x, scale: 0 } => {
            Some(VariantNum::Int(x))
        }
        VariantRef::Float64(x) => Some(VariantNum::Float(x)),
        VariantRef::Decimal16 { value, scale: 0 } => Some(i128_num(value)),
        VariantRef::Decimal4 { value, scale } => {
            Some(VariantNum::Float(decimal_to_f64(i128::from(value), scale)))
        }
        VariantRef::Decimal8 { value, scale } => {
            Some(VariantNum::Float(decimal_to_f64(i128::from(value), scale)))
        }
        VariantRef::Decimal16 { value, scale } => {
            Some(VariantNum::Float(decimal_to_f64(value, scale)))
        }
        _ => None,
    }
}

/// Extracts a numeric [`VariantNum`] from physical row `row` of `col`.
#[inline]
#[must_use]
pub(crate) fn extract_variant_num(col: &ColumnVector<'_>, row: usize) -> Option<VariantNum> {
    let (col, row) = unwrap_dict(col, row);
    match &col.data {
        ColumnData::Variant(vc) => vc.value_ref(row).and_then(decode_variant_num),
        ColumnData::Constant { value, .. } => match value {
            ScalarValue::Variant(framed) => decode_variant_framed(framed)
                .and_then(|(m, raw)| VariantRef::decode(m, raw))
                .and_then(decode_variant_num),
            ScalarValue::Int32(v) => Some(VariantNum::Int(i64::from(*v))),
            ScalarValue::Int64(v) => Some(VariantNum::Int(*v)),
            ScalarValue::UInt64(v) => {
                Some(i64::try_from(*v).map_or(VariantNum::Float(*v as f64), VariantNum::Int))
            }
            ScalarValue::Int128(v)
            | ScalarValue::Decimal128 {
                value: v, scale: 0, ..
            } => Some(i64::try_from(*v).map_or(VariantNum::Float(*v as f64), VariantNum::Int)),
            ScalarValue::Decimal128 { value, scale, .. } => {
                Some(VariantNum::Float(decimal_to_f64(*value, *scale)))
            }
            ScalarValue::Float64(v) => Some(VariantNum::Float(*v)),
            _ => None,
        },
        _ => None,
    }
}

/// Extracts an `i64` from physical row `row` of `col`.
#[inline]
#[must_use]
pub(crate) fn extract_col_i64(col: &ColumnVector<'_>, row: usize) -> Option<i64> {
    let (col, row) = unwrap_dict(col, row);
    match &col.data {
        ColumnData::FlatI64(v) => Some(v[row]),
        ColumnData::FlatI32(v) => Some(i64::from(v[row])),
        ColumnData::FlatI128(v) => i64::try_from(v[row]).ok(),
        ColumnData::Constant { value, .. } => match *value {
            ScalarValue::Int64(v) | ScalarValue::Timestamp64 { ticks: v, .. } => Some(v),
            ScalarValue::Int32(v) | ScalarValue::Date32(v) => Some(i64::from(v)),
            ScalarValue::Decimal128 { value: v, .. } => i64::try_from(v).ok(),
            _ => None,
        },
        _ => None,
    }
}

/// Extracts an `i128` from physical row `row` of `col`.
#[inline]
#[must_use]
pub(crate) fn extract_col_i128(col: &ColumnVector<'_>, row: usize) -> Option<i128> {
    let (col, row) = unwrap_dict(col, row);
    match &col.data {
        ColumnData::FlatI32(v) => Some(i128::from(v[row])),
        ColumnData::FlatI64(v) => Some(i128::from(v[row])),
        ColumnData::FlatU64(v) => Some(i128::from(v[row])),
        ColumnData::FlatI128(v) => Some(v[row]),
        ColumnData::Constant { value, .. } => match *value {
            ScalarValue::Int32(x) | ScalarValue::Date32(x) => Some(i128::from(x)),
            ScalarValue::Int64(x) | ScalarValue::Timestamp64 { ticks: x, .. } => {
                Some(i128::from(x))
            }
            ScalarValue::UInt64(x) => Some(i128::from(x)),
            ScalarValue::Int128(x) | ScalarValue::Decimal128 { value: x, .. } => Some(x),
            _ => None,
        },
        _ => None,
    }
}

/// Extracts an `f64` from physical row `row` of `col` (including `Variant` payloads).
#[inline]
#[must_use]
pub(crate) fn extract_col_f64(col: &ColumnVector<'_>, row: usize) -> Option<f64> {
    let (col, row) = unwrap_dict(col, row);
    match &col.data {
        ColumnData::FlatF64(v) => Some(v[row]),
        ColumnData::FlatI64(v) => Some(v[row] as f64),
        ColumnData::FlatU64(v) => Some(v[row] as f64),
        ColumnData::FlatI32(v) => Some(f64::from(v[row])),
        _ => extract_variant_num(col, row).map(|n| match n {
            VariantNum::Int(i) => i as f64,
            VariantNum::Float(f) => f,
        }),
    }
}

/// Extracts a `bool` from physical row `row` of `col`.
#[inline]
#[must_use]
pub(crate) fn extract_col_bool(col: &ColumnVector<'_>, row: usize) -> Option<bool> {
    let (col, row) = unwrap_dict(col, row);
    match &col.data {
        ColumnData::FlatBool(v) => Some(v[row] != 0),
        ColumnData::Constant {
            value: ScalarValue::Bool(b),
            ..
        } => Some(*b),
        _ => None,
    }
}

/// Extracts a byte slice from physical row `row` of a `Utf8`/`Binary` column.
#[inline]
#[must_use]
pub(crate) fn extract_col_bytes<'a>(col: &'a ColumnVector<'_>, row: usize) -> Option<&'a [u8]> {
    let (col, row) = unwrap_dict(col, row);
    match &col.data {
        ColumnData::StringView { views, buffers } => Some(views[row].as_bytes(buffers.as_slice())),
        ColumnData::Constant { value, .. } => match value {
            ScalarValue::Utf8(s) => Some(s.as_bytes()),
            ScalarValue::Binary(b) => Some(b.as_slice()),
            _ => None,
        },
        _ => None,
    }
}

#[inline]
fn cmp_framed_variant_with(a: &[u8], b: &[u8], minmax: bool) -> Ordering {
    let ra = decode_variant_framed(a).and_then(|(ma, va)| VariantRef::decode(ma, va));
    let rb = decode_variant_framed(b).and_then(|(mb, vb)| VariantRef::decode(mb, vb));
    match (ra, rb) {
        (Some(ra), Some(rb)) if minmax => ra.cmp_sql_minmax(&rb),
        (Some(ra), Some(rb)) => ra.cmp_jq_total(&rb),
        _ => a.cmp(b),
    }
}

/// Compares two self-contained framed Parquet VARIANT v1 payloads under canonical jq total order.
#[inline]
#[must_use]
pub(crate) fn cmp_framed_variant(a: &[u8], b: &[u8]) -> Ordering {
    cmp_framed_variant_with(a, b, false)
}

/// Compares two self-contained framed Parquet VARIANT v1 payloads for SQL `MIN`/`MAX` aligned
/// with DuckDB `Sql3vl` float order (`-inf < finite < +inf < NaN`).
#[inline]
#[must_use]
pub(crate) fn cmp_framed_variant_minmax(a: &[u8], b: &[u8]) -> Ordering {
    cmp_framed_variant_with(a, b, true)
}

#[inline]
fn scalar_as_decimal(s: &ScalarValue) -> Option<(i128, i8)> {
    match *s {
        ScalarValue::Int32(v) => Some((i128::from(v), 0)),
        ScalarValue::Int64(v) => Some((i128::from(v), 0)),
        ScalarValue::UInt64(v) => Some((i128::from(v), 0)),
        ScalarValue::Int128(v) => Some((v, 0)),
        ScalarValue::Decimal128 { value, scale, .. } => Some((value, scale)),
        _ => None,
    }
}

/// Effective `nulls_first` flag for a [`SortKey`] under [`CmpMode`].
#[inline(always)]
#[must_use]
pub(crate) const fn effective_nulls_first(key: &SortKey, mode: CmpMode) -> bool {
    match mode {
        CmpMode::JqTotalOrder => !key.descending,
        CmpMode::Sql3vl => key.nulls_first,
    }
}

/// Compares two [`ScalarValue`]s under `key` direction/nulls and `cmp_mode`.
#[must_use]
pub(crate) fn cmp_scalars(
    a: &ScalarValue,
    b: &ScalarValue,
    key: &SortKey,
    cmp_mode: CmpMode,
) -> Ordering {
    cmp_scalars_depth(a, b, key, cmp_mode, 0)
}

fn cmp_scalars_depth(
    a: &ScalarValue,
    b: &ScalarValue,
    key: &SortKey,
    cmp_mode: CmpMode,
    depth: usize,
) -> Ordering {
    if let Some(ord) =
        super::sort::cmp_nulls(a.is_null_or_absent(), b.is_null_or_absent(), key, cmp_mode)
    {
        return ord;
    }

    let raw = match (scalar_as_decimal(a), scalar_as_decimal(b), a, b) {
        (Some((vx, sx)), Some((vy, sy)), _, _) => cmp_decimal128_exact(vx, sx, vy, sy),
        (Some((vx, sx)), _, _, ScalarValue::Float64(fy)) => {
            if fy.is_nan() {
                Ordering::Greater
            } else {
                cmp_decimal_vs_f64(vx, sx, *fy).unwrap_or(Ordering::Equal)
            }
        }
        (_, Some((vy, sy)), ScalarValue::Float64(fx), _) => {
            if fx.is_nan() {
                Ordering::Less
            } else {
                cmp_decimal_vs_f64(vy, sy, *fx)
                    .map(Ordering::reverse)
                    .unwrap_or(Ordering::Equal)
            }
        }
        (_, _, ScalarValue::Float64(x), ScalarValue::Float64(y)) => {
            f64_to_sortable_u64(*x).cmp(&f64_to_sortable_u64(*y))
        }
        (_, _, ScalarValue::Bool(x), ScalarValue::Bool(y)) => x.cmp(y),
        (_, _, x, y)
            if cmp_mode == CmpMode::Sql3vl
                && temporal_to_nanos(x).is_some()
                && temporal_to_nanos(y).is_some() =>
        {
            temporal_to_nanos(x).cmp(&temporal_to_nanos(y))
        }
        (_, _, ScalarValue::Date32(x), ScalarValue::Date32(y)) => x.cmp(y),
        (
            _,
            _,
            ScalarValue::Timestamp64 {
                ticks: x, unit: ux, ..
            },
            ScalarValue::Timestamp64 {
                ticks: y, unit: uy, ..
            },
        ) => timestamp_to_nanos(*x, *ux).cmp(&timestamp_to_nanos(*y, *uy)),
        (_, _, ScalarValue::Utf8(x), ScalarValue::Utf8(y)) => x.as_bytes().cmp(y.as_bytes()),
        (_, _, ScalarValue::Binary(x), ScalarValue::Binary(y)) => x.as_slice().cmp(y.as_slice()),
        (_, _, ScalarValue::Variant(x), ScalarValue::Variant(y)) => cmp_framed_variant(x, y),
        (_, _, ScalarValue::List(xs), ScalarValue::List(ys)) => {
            if depth >= crate::model::columnar::MAX_VARIANT_DEPTH {
                Ordering::Equal
            } else {
                let elem_key = SortKey::asc(0);
                xs.iter()
                    .zip(ys.iter())
                    .find_map(|(x, y)| {
                        let o = cmp_scalars_depth(x, y, &elem_key, cmp_mode, depth + 1);
                        (o != Ordering::Equal).then_some(o)
                    })
                    .unwrap_or_else(|| xs.len().cmp(&ys.len()))
            }
        }
        (_, _, ScalarValue::Struct(xs), ScalarValue::Struct(ys)) => {
            if depth >= crate::model::columnar::MAX_VARIANT_DEPTH {
                Ordering::Equal
            } else {
                let mut sx: alloc::vec::Vec<&(alloc::boxed::Box<str>, ScalarValue)> =
                    xs.iter().collect();
                let mut sy: alloc::vec::Vec<&(alloc::boxed::Box<str>, ScalarValue)> =
                    ys.iter().collect();
                sx.sort_unstable_by(|(ka, _), (kb, _)| ka.as_bytes().cmp(kb.as_bytes()));
                sy.sort_unstable_by(|(ka, _), (kb, _)| ka.as_bytes().cmp(kb.as_bytes()));
                let key_ord = sx
                    .iter()
                    .zip(sy.iter())
                    .find_map(|((ka, _), (kb, _))| {
                        let o = ka.as_bytes().cmp(kb.as_bytes());
                        (o != Ordering::Equal).then_some(o)
                    })
                    .unwrap_or_else(|| sx.len().cmp(&sy.len()));
                if key_ord != Ordering::Equal {
                    key_ord
                } else {
                    let elem_key = SortKey::asc(0);
                    sx.iter()
                        .zip(sy.iter())
                        .find_map(|((_, va), (_, vb))| {
                            let o = cmp_scalars_depth(va, vb, &elem_key, cmp_mode, depth + 1);
                            (o != Ordering::Equal).then_some(o)
                        })
                        .unwrap_or(Ordering::Equal)
                }
            }
        }
        _ => scalar_type_rank(a).cmp(&scalar_type_rank(b)),
    };
    if key.descending { raw.reverse() } else { raw }
}

const fn temporal_to_nanos(v: &ScalarValue) -> Option<i128> {
    match *v {
        ScalarValue::Date32(d) => Some((d as i128) * 86_400_000_000_000),
        ScalarValue::Timestamp64 { ticks, unit, .. } => Some(timestamp_to_nanos(ticks, unit)),
        _ => None,
    }
}

const fn scalar_type_rank(v: &ScalarValue) -> u8 {
    match v {
        ScalarValue::Null | ScalarValue::Absent => 0,
        ScalarValue::Bool(_) => 1,
        ScalarValue::Int32(_)
        | ScalarValue::Int64(_)
        | ScalarValue::UInt64(_)
        | ScalarValue::Int128(_)
        | ScalarValue::Decimal128 { .. }
        | ScalarValue::Float64(_) => 2,
        ScalarValue::Utf8(_) => 3,
        ScalarValue::Binary(_) => 4,
        ScalarValue::Date32(_) => 5,
        ScalarValue::Timestamp64 { .. } => 6,
        ScalarValue::Variant(_) => 7,
        ScalarValue::List(_) => 8,
        ScalarValue::Struct(_) => 9,
    }
}

/// Wrapper around [`ScalarValue`] implementing total [`Ord`] via [`cmp_scalars`] with
/// `NULL == NULL` semantics for deduplication, set operations, and grouping.
#[derive(Debug, Clone)]
pub(crate) struct OrdScalar(pub(crate) ScalarValue);
impl PartialEq for OrdScalar {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for OrdScalar {}
impl PartialOrd for OrdScalar {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for OrdScalar {
    fn cmp(&self, other: &Self) -> Ordering {
        if self.0.is_null_or_absent() && other.0.is_null_or_absent() {
            return Ordering::Equal;
        }
        cmp_scalars(&self.0, &other.0, &SortKey::asc(0), CmpMode::Sql3vl)
    }
}

/// Maps a [`ScalarValue`] to its corresponding [`LogicalType`].
#[inline]
#[must_use]
pub(crate) fn scalar_logical_type(v: &ScalarValue) -> LogicalType {
    match v {
        ScalarValue::Null | ScalarValue::Absent => LogicalType::Null,
        ScalarValue::Bool(_) => LogicalType::Bool,
        ScalarValue::Int32(_) => LogicalType::Int32,
        ScalarValue::Date32(_) => LogicalType::Date32,
        ScalarValue::Int64(_) => LogicalType::Int64,
        ScalarValue::UInt64(_) => LogicalType::UInt64,
        ScalarValue::Timestamp64 { unit, tz_id, .. } => LogicalType::Timestamp64 {
            unit: *unit,
            tz_id: *tz_id,
        },
        ScalarValue::Int128(_) => LogicalType::Decimal {
            precision: 38,
            scale: 0,
        },
        ScalarValue::Decimal128 {
            precision, scale, ..
        } => LogicalType::Decimal {
            precision: *precision,
            scale: *scale,
        },
        ScalarValue::Float64(_) => LogicalType::Float64,
        ScalarValue::Utf8(_) => LogicalType::Utf8,
        ScalarValue::Binary(_) => LogicalType::Binary,
        ScalarValue::Variant(_) => LogicalType::Variant,
        ScalarValue::List(items) => {
            let elem_ty = items
                .iter()
                .find(|x| !x.is_null_or_absent())
                .map_or(LogicalType::Null, scalar_logical_type);
            LogicalType::List(alloc::boxed::Box::new(elem_ty))
        }
        ScalarValue::Struct(fields) => LogicalType::Struct(
            fields
                .iter()
                .map(|(n, fv)| (n.clone(), scalar_logical_type(fv)))
                .collect(),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::boxed::Box;
    use alloc::vec;

    #[test]
    fn cmp_scalars_orders_lists_and_structs_recursively() {
        let k = SortKey::asc(0);
        let l1 = ScalarValue::List(vec![ScalarValue::Int64(1), ScalarValue::Int64(2)]);
        let l2 = ScalarValue::List(vec![ScalarValue::Int64(1), ScalarValue::Int64(3)]);
        let l_short = ScalarValue::List(vec![ScalarValue::Int64(1)]);
        assert_eq!(
            cmp_scalars(&l1, &l2, &k, CmpMode::JqTotalOrder),
            Ordering::Less
        );
        assert_eq!(
            cmp_scalars(&l_short, &l1, &k, CmpMode::Sql3vl),
            Ordering::Less
        );
        assert_eq!(
            cmp_scalars(&l1, &l1, &k, CmpMode::JqTotalOrder),
            Ordering::Equal
        );

        let s1 = ScalarValue::Struct(vec![
            (Box::from("b"), ScalarValue::Int64(2)),
            (Box::from("a"), ScalarValue::Int64(1)),
        ]);
        let s2 = ScalarValue::Struct(vec![
            (Box::from("a"), ScalarValue::Int64(1)),
            (Box::from("b"), ScalarValue::Int64(2)),
        ]);
        let s3 = ScalarValue::Struct(vec![
            (Box::from("a"), ScalarValue::Int64(1)),
            (Box::from("b"), ScalarValue::Int64(3)),
        ]);
        let s4 = ScalarValue::Struct(vec![(Box::from("b"), ScalarValue::Int64(0))]);
        assert_eq!(
            cmp_scalars(&s1, &s2, &k, CmpMode::JqTotalOrder),
            Ordering::Equal
        );
        assert_eq!(
            cmp_scalars(&s2, &s3, &k, CmpMode::JqTotalOrder),
            Ordering::Less
        );
        assert_eq!(cmp_scalars(&s2, &s4, &k, CmpMode::Sql3vl), Ordering::Less);
    }
}
