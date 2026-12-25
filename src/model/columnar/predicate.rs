//! Format-agnostic pushdown predicates, row-group/page statistics pruning, and tight column
//! predicate evaluation.
//!
//! Lives in `crate::model::columnar` so format readers (`crate::formats::csv`,
//! `crate::formats::parquet`) can evaluate pushed predicates directly without depending on
//! `crate::ir`.

use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use super::hash::cmp_i64_f64;
use super::planar::{ArrowValidity, State4};
use super::variant::UNION_TAG_NON_VALUE;
use super::{BufferBacking, ColumnData, ColumnVector, LogicalType, ScalarValue, StringView};

/// Binary comparison operator for [`PredicateOp::Cmp`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum CmpOp {
    /// Equal (`=`).
    Eq,
    /// Not equal (`!=`).
    Ne,
    /// Strictly less than (`<`).
    Lt,
    /// Less than or equal (`<=`).
    Le,
    /// Strictly greater than (`>`).
    Gt,
    /// Greater than or equal (`>=`).
    Ge,
}

/// Format-agnostic single-column filter predicate.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum PredicateOp {
    /// Comparison against a constant scalar.
    Cmp(CmpOp, ScalarValue),
    /// Range test `lo <=/< x <=/< hi`.
    Between {
        /// Lower range bound.
        lo: ScalarValue,
        /// Upper range bound.
        hi: ScalarValue,
        /// `true` for `>= lo`, `false` for `> lo`.
        lo_inclusive: bool,
        /// `true` for `<= hi`, `false` for `< hi`.
        hi_inclusive: bool,
    },
    /// Membership test against a finite list of candidate scalars.
    InList(Vec<ScalarValue>),
    /// Matches rows whose column value is null.
    IsNull,
    /// Matches rows whose column value is non-null.
    IsNotNull,
}

/// Column index paired with a [`PredicateOp`] for scan pushdown.
#[derive(Debug, Clone, PartialEq)]
pub struct ScanPredicate {
    /// Zero-based projected column index.
    pub col: usize,
    /// Predicate operation evaluated on `col`.
    pub op: PredicateOp,
}

fn scalar_as_i128(s: &ScalarValue) -> Option<i128> {
    match *s {
        ScalarValue::Int32(v) | ScalarValue::Date32(v) => Some(i128::from(v)),
        ScalarValue::Int64(v) | ScalarValue::Timestamp64 { ticks: v, .. } => Some(i128::from(v)),
        ScalarValue::Int128(v)
        | ScalarValue::Decimal128 {
            value: v, scale: 0, ..
        } => Some(v),
        _ => None,
    }
}

fn scalar_as_decimal(s: &ScalarValue) -> Option<(i128, i8)> {
    match *s {
        ScalarValue::Decimal128 { value, scale, .. } => Some((value, scale)),
        _ => scalar_as_i128(s).map(|v| (v, 0)),
    }
}

fn scalar_as_f64(s: &ScalarValue) -> Option<f64> {
    match *s {
        ScalarValue::Float64(v) => Some(v),
        ScalarValue::Int32(v) => Some(f64::from(v)),
        _ => None,
    }
}

fn scalar_as_bytes(s: &ScalarValue) -> Option<&[u8]> {
    match s {
        ScalarValue::Utf8(v) => Some(v.as_bytes()),
        ScalarValue::Binary(v) => Some(v.as_slice()),
        _ => None,
    }
}

#[inline(always)]
fn eval_ord(ord: Ordering, op: CmpOp) -> bool {
    match op {
        CmpOp::Eq => ord == Ordering::Equal,
        CmpOp::Ne => ord != Ordering::Equal,
        CmpOp::Lt => ord == Ordering::Less,
        CmpOp::Le => ord != Ordering::Greater,
        CmpOp::Gt => ord == Ordering::Greater,
        CmpOp::Ge => ord != Ordering::Less,
    }
}

#[inline(always)]
fn eval_f64_cmp(lhs: f64, rhs: f64, op: CmpOp) -> bool {
    match op {
        CmpOp::Eq => lhs == rhs,
        CmpOp::Ne => lhs != rhs,
        CmpOp::Lt => lhs < rhs,
        CmpOp::Le => lhs <= rhs,
        CmpOp::Gt => lhs > rhs,
        CmpOp::Ge => lhs >= rhs,
    }
}

#[inline(always)]
const fn bound_ops(lo_inc: bool, hi_inc: bool) -> (CmpOp, CmpOp) {
    (
        if lo_inc { CmpOp::Ge } else { CmpOp::Gt },
        if hi_inc { CmpOp::Le } else { CmpOp::Lt },
    )
}

fn cmp_decimal128_exact(a: i128, sa: i8, b: i128, sb: i8) -> Ordering {
    let sign = a.signum().cmp(&b.signum());
    if sign != Ordering::Equal || sa == sb {
        return if sign != Ordering::Equal {
            sign
        } else {
            a.cmp(&b)
        };
    }
    let scale_cmp = |sv: i128, bv: i128, d: u32| {
        10i128
            .checked_pow(d)
            .and_then(|p| sv.checked_mul(p))
            .map_or_else(
                || {
                    if sv >= 0 {
                        Ordering::Greater
                    } else {
                        Ordering::Less
                    }
                },
                |scaled| scaled.cmp(&bv),
            )
    };
    if sa < sb {
        scale_cmp(a, b, (i32::from(sb) - i32::from(sa)) as u32)
    } else {
        scale_cmp(b, a, (i32::from(sa) - i32::from(sb)) as u32).reverse()
    }
}

fn cmp_stats_scalars(a: &ScalarValue, b: &ScalarValue) -> Option<Ordering> {
    match (a, b) {
        (ScalarValue::Bool(x), ScalarValue::Bool(y)) => Some(x.cmp(y)),
        (ScalarValue::Float64(x), ScalarValue::Float64(y)) => x.partial_cmp(y),
        (ScalarValue::Utf8(x), ScalarValue::Utf8(y)) => Some(x.as_bytes().cmp(y.as_bytes())),
        (ScalarValue::Binary(x), ScalarValue::Binary(y)) => Some(x.as_slice().cmp(y.as_slice())),
        _ => scalar_as_decimal(a)
            .zip(scalar_as_decimal(b))
            .map(|((x, sx), (y, sy))| cmp_decimal128_exact(x, sx, y, sy)),
    }
}

/// Sound SQL three-valued logic (3VL) row-group / page-index statistics pruning test.
///
/// Returns `false` **only** when `(min, max, null_count, row_count)` prove that no row in the
/// group can satisfy `pred`. Returns `true` whenever a match is possible or statistics are
/// missing, incompatible, or contain `NaN`.
#[must_use]
pub fn eval_stats_may_match(
    pred: &ScanPredicate,
    min: &ScalarValue,
    max: &ScalarValue,
    null_count: u64,
    row_count: u64,
) -> bool {
    if row_count == 0 {
        return false;
    }
    let min_max_ok = !min.is_null_or_absent() && !max.is_null_or_absent();
    match &pred.op {
        PredicateOp::IsNull => null_count > 0,
        PredicateOp::IsNotNull => null_count < row_count,
        PredicateOp::Cmp(op, target) => {
            if null_count >= row_count || target.is_null_or_absent() {
                return false;
            }
            if !min_max_ok {
                return true;
            }
            let (Some(min_c), Some(max_c)) = (
                cmp_stats_scalars(min, target),
                cmp_stats_scalars(max, target),
            ) else {
                return true;
            };
            match op {
                CmpOp::Eq => min_c != Ordering::Greater && max_c != Ordering::Less,
                CmpOp::Ne => {
                    matches!(min, ScalarValue::Float64(_))
                        || matches!(max, ScalarValue::Float64(_))
                        || matches!(target, ScalarValue::Float64(_))
                        || !(min_c == Ordering::Equal && max_c == Ordering::Equal)
                }
                CmpOp::Lt => min_c == Ordering::Less,
                CmpOp::Le => min_c != Ordering::Greater,
                CmpOp::Gt => max_c == Ordering::Greater,
                CmpOp::Ge => max_c != Ordering::Less,
            }
        }
        PredicateOp::Between {
            lo,
            hi,
            lo_inclusive,
            hi_inclusive,
        } => {
            if null_count >= row_count || lo.is_null_or_absent() || hi.is_null_or_absent() {
                return false;
            }
            if let Some(o) = cmp_stats_scalars(lo, hi)
                && (o == Ordering::Greater
                    || (o == Ordering::Equal && !(*lo_inclusive && *hi_inclusive)))
            {
                return false;
            }
            if !min_max_ok {
                return true;
            }
            let (Some(max_lo), Some(min_hi)) =
                (cmp_stats_scalars(max, lo), cmp_stats_scalars(min, hi))
            else {
                return true;
            };
            let (lo_op, hi_op) = bound_ops(*lo_inclusive, *hi_inclusive);
            eval_ord(max_lo, lo_op) && eval_ord(min_hi, hi_op)
        }
        PredicateOp::InList(list) => {
            if null_count >= row_count || list.is_empty() {
                return false;
            }
            if !min_max_ok {
                return list.iter().any(|v| !v.is_null_or_absent());
            }
            list.iter().filter(|v| !v.is_null_or_absent()).any(|item| {
                match (cmp_stats_scalars(min, item), cmp_stats_scalars(max, item)) {
                    (Some(min_c), Some(max_c)) => {
                        min_c != Ordering::Greater && max_c != Ordering::Less
                    }
                    _ => true,
                }
            })
        }
    }
}

fn cmp_i128_vs_f64_exact(i: i128, f: f64) -> Option<Ordering> {
    if f.is_nan() {
        return None;
    }
    if let Ok(i64v) = i64::try_from(i) {
        return cmp_i64_f64(i64v, f);
    }
    if f.is_infinite() {
        return Some(if f.is_sign_positive() {
            Ordering::Less
        } else {
            Ordering::Greater
        });
    }
    if (i < 0) != (f.is_sign_negative() && f != 0.0) {
        return Some(if i < 0 {
            Ordering::Less
        } else {
            Ordering::Greater
        });
    }
    const TWO_POW_128: f64 = 340_282_366_920_938_463_463_374_607_431_768_211_456.0;
    let fa = f.abs();
    let mag_ord = if fa >= TWO_POW_128 {
        Ordering::Less
    } else {
        let t = fa as u128;
        i.unsigned_abs().cmp(&t).then_with(|| {
            if (t as f64) != fa {
                Ordering::Less
            } else {
                Ordering::Equal
            }
        })
    };
    Some(if i < 0 { mag_ord.reverse() } else { mag_ord })
}

fn cmp_decimal_vs_f64(v: i128, scale: i8, f: f64) -> Option<Ordering> {
    if scale == 0 {
        return cmp_i128_vs_f64_exact(v, f);
    }
    if f.is_nan() {
        return None;
    }
    if f.is_infinite() {
        return Some(if f.is_sign_positive() {
            Ordering::Less
        } else {
            Ordering::Greater
        });
    }
    const TWO_POW_127: f64 = 170_141_183_460_469_231_731_687_303_715_884_105_728.0;
    if f.abs() < TWO_POW_127 && ((f as i128) as f64) == f {
        return Some(cmp_decimal128_exact(v, scale, f as i128, 0));
    }
    let (mut factor, mut base, mut exp) = (1.0f64, 10.0f64, i32::from(scale).unsigned_abs());
    while exp > 0 {
        if (exp & 1) != 0 {
            factor *= base;
        }
        base *= base;
        exp >>= 1;
    }
    (if scale > 0 {
        (v as f64) / factor
    } else {
        (v as f64) * factor
    })
    .partial_cmp(&f)
}

#[inline]
fn eval_opt_ord(ord: Option<Ordering>, op: CmpOp) -> bool {
    ord.map_or(op == CmpOp::Ne, |o| eval_ord(o, op))
}

fn cmp_f64_vs_scalar(v: f64, target: &ScalarValue, op: CmpOp) -> Option<bool> {
    match *target {
        ScalarValue::Float64(rhs) => Some(eval_f64_cmp(v, rhs, op)),
        ScalarValue::Int32(rhs) => Some(eval_f64_cmp(v, f64::from(rhs), op)),
        ScalarValue::Int64(rhs) => {
            Some(eval_opt_ord(cmp_i64_f64(rhs, v).map(Ordering::reverse), op))
        }
        ScalarValue::Int128(rhs) => Some(eval_opt_ord(
            cmp_i128_vs_f64_exact(rhs, v).map(Ordering::reverse),
            op,
        )),
        ScalarValue::Decimal128 { value, scale, .. } => Some(eval_opt_ord(
            cmp_decimal_vs_f64(value, scale, v).map(Ordering::reverse),
            op,
        )),
        _ => None,
    }
}

fn cmp_i128_vs_scalar(v: i128, target: &ScalarValue, op: CmpOp) -> Option<bool> {
    if let Some((rhs, scale)) = scalar_as_decimal(target) {
        Some(eval_ord(cmp_decimal128_exact(v, 0, rhs, scale), op))
    } else if let ScalarValue::Float64(rhs) = *target {
        Some(eval_opt_ord(cmp_i128_vs_f64_exact(v, rhs), op))
    } else {
        None
    }
}

#[inline(always)]
fn push_where(
    sel_in: Option<&[u32]>,
    raw_len: usize,
    sel_out: &mut Vec<u32>,
    mut pred: impl FnMut(usize) -> bool,
) {
    match sel_in {
        None => {
            for r in 0..raw_len {
                if pred(r) {
                    sel_out.push(r as u32);
                }
            }
        }
        Some(sel) => {
            for &r in sel {
                if pred(r as usize) {
                    sel_out.push(r);
                }
            }
        }
    }
}

#[inline(always)]
fn eval_rows(
    col: &ColumnVector,
    sel_in: Option<&[u32]>,
    raw_len: usize,
    sel_out: &mut Vec<u32>,
    mut pred: impl FnMut(usize) -> bool,
) {
    match col.arrow_validity() {
        ArrowValidity::AllValid => push_where(sel_in, raw_len, sel_out, pred),
        ArrowValidity::Bitmap(bm) => {
            push_where(sel_in, raw_len, sel_out, |r| bm.is_valid(r) && pred(r))
        }
        ArrowValidity::HasPlanar => {
            push_where(sel_in, raw_len, sel_out, |r| col.is_valid(r) && pred(r))
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_num_between_in<T: Copy, F: Fn(T, &ScalarValue, CmpOp) -> Option<bool>>(
    vals: &[T],
    col: &ColumnVector,
    op: &PredicateOp,
    sel_in: Option<&[u32]>,
    raw_len: usize,
    sel_out: &mut Vec<u32>,
    zero: T,
    cmp_scalar: F,
) {
    match op {
        PredicateOp::Between {
            lo,
            hi,
            lo_inclusive,
            hi_inclusive,
        } => {
            let (lo_op, hi_op) = bound_ops(*lo_inclusive, *hi_inclusive);
            if cmp_scalar(zero, lo, lo_op).is_some() && cmp_scalar(zero, hi, hi_op).is_some() {
                eval_rows(col, sel_in, raw_len, sel_out, |i| {
                    cmp_scalar(vals[i], lo, lo_op).unwrap_or(false)
                        && cmp_scalar(vals[i], hi, hi_op).unwrap_or(false)
                });
            }
        }
        PredicateOp::InList(list) if !list.is_empty() => {
            eval_rows(col, sel_in, raw_len, sel_out, |i| {
                list.iter()
                    .any(|s| cmp_scalar(vals[i], s, CmpOp::Eq).unwrap_or(false))
            });
        }
        _ => {}
    }
}

fn eval_int_slice<T: Copy + Into<i128>>(
    vals: &[T],
    col: &ColumnVector,
    op: &PredicateOp,
    sel_in: Option<&[u32]>,
    raw_len: usize,
    sel_out: &mut Vec<u32>,
) {
    match op {
        PredicateOp::Cmp(cmp, target) => {
            if let Some(rhs) = scalar_as_i128(target) {
                eval_rows(col, sel_in, raw_len, sel_out, |i| {
                    eval_ord(vals[i].into().cmp(&rhs), *cmp)
                });
            } else if cmp_i128_vs_scalar(0, target, *cmp).is_some() {
                eval_rows(col, sel_in, raw_len, sel_out, |i| {
                    cmp_i128_vs_scalar(vals[i].into(), target, *cmp).unwrap_or(false)
                });
            }
        }
        PredicateOp::Between {
            lo,
            hi,
            lo_inclusive,
            hi_inclusive,
        } if scalar_as_i128(lo).is_some() && scalar_as_i128(hi).is_some() => {
            let (lo_v, hi_v) = (scalar_as_i128(lo).unwrap(), scalar_as_i128(hi).unwrap());
            let (lo_op, hi_op) = bound_ops(*lo_inclusive, *hi_inclusive);
            eval_rows(col, sel_in, raw_len, sel_out, |i| {
                let v = vals[i].into();
                eval_ord(v.cmp(&lo_v), lo_op) && eval_ord(v.cmp(&hi_v), hi_op)
            });
        }
        PredicateOp::InList(list)
            if !list.is_empty()
                && !list.iter().any(|s| {
                    matches!(s, ScalarValue::Float64(_) | ScalarValue::Decimal128 { .. })
                }) =>
        {
            let targets: Vec<i128> = list.iter().filter_map(scalar_as_i128).collect();
            if !targets.is_empty() {
                eval_rows(col, sel_in, raw_len, sel_out, |i| {
                    targets.contains(&vals[i].into())
                });
            }
        }
        _ => {
            eval_num_between_in(
                vals,
                col,
                op,
                sel_in,
                raw_len,
                sel_out,
                vals[0],
                |v, s, c| cmp_i128_vs_scalar(v.into(), s, c),
            );
        }
    }
}

fn eval_f64_slice(
    vals: &[f64],
    col: &ColumnVector,
    op: &PredicateOp,
    sel_in: Option<&[u32]>,
    raw_len: usize,
    sel_out: &mut Vec<u32>,
) {
    match op {
        PredicateOp::Cmp(cmp, target) => {
            if let Some(rhs) = scalar_as_f64(target) {
                eval_rows(col, sel_in, raw_len, sel_out, |i| {
                    eval_f64_cmp(vals[i], rhs, *cmp)
                });
            } else if cmp_f64_vs_scalar(0.0, target, *cmp).is_some() {
                eval_rows(col, sel_in, raw_len, sel_out, |i| {
                    cmp_f64_vs_scalar(vals[i], target, *cmp).unwrap_or(false)
                });
            }
        }
        PredicateOp::Between {
            lo,
            hi,
            lo_inclusive,
            hi_inclusive,
        } if scalar_as_f64(lo).is_some() && scalar_as_f64(hi).is_some() => {
            let (lo_v, hi_v) = (scalar_as_f64(lo).unwrap(), scalar_as_f64(hi).unwrap());
            let (lo_op, hi_op) = bound_ops(*lo_inclusive, *hi_inclusive);
            eval_rows(col, sel_in, raw_len, sel_out, |i| {
                eval_f64_cmp(vals[i], lo_v, lo_op) && eval_f64_cmp(vals[i], hi_v, hi_op)
            });
        }
        _ => {
            eval_num_between_in(
                vals,
                col,
                op,
                sel_in,
                raw_len,
                sel_out,
                0.0,
                cmp_f64_vs_scalar,
            );
        }
    }
}

fn eval_bool_slice(
    vals: &[u8],
    col: &ColumnVector,
    op: &PredicateOp,
    sel_in: Option<&[u32]>,
    raw_len: usize,
    sel_out: &mut Vec<u32>,
) {
    match op {
        PredicateOp::Cmp(cmp, ScalarValue::Bool(rhs)) => {
            eval_rows(col, sel_in, raw_len, sel_out, |i| {
                eval_ord((vals[i] != 0).cmp(rhs), *cmp)
            });
        }
        PredicateOp::Between {
            lo: ScalarValue::Bool(lo_v),
            hi: ScalarValue::Bool(hi_v),
            lo_inclusive,
            hi_inclusive,
        } => {
            let (lo_op, hi_op) = bound_ops(*lo_inclusive, *hi_inclusive);
            eval_rows(col, sel_in, raw_len, sel_out, |i| {
                let v = vals[i] != 0;
                eval_ord(v.cmp(lo_v), lo_op) && eval_ord(v.cmp(hi_v), hi_op)
            });
        }
        PredicateOp::InList(list) => {
            let has_false = list.iter().any(|x| matches!(x, ScalarValue::Bool(false)));
            let has_true = list.iter().any(|x| matches!(x, ScalarValue::Bool(true)));
            if has_false || has_true {
                eval_rows(col, sel_in, raw_len, sel_out, |i| {
                    if vals[i] != 0 { has_true } else { has_false }
                });
            }
        }
        _ => {}
    }
}

fn eval_string_view_slice(
    views: &[StringView],
    buffers: &[BufferBacking<'_>],
    col: &ColumnVector,
    op: &PredicateOp,
    sel_in: Option<&[u32]>,
    raw_len: usize,
    sel_out: &mut Vec<u32>,
) {
    match op {
        PredicateOp::Cmp(cmp @ (CmpOp::Eq | CmpOp::Ne), target) => {
            let Some(rhs) = scalar_as_bytes(target) else {
                return;
            };
            let want_eq = matches!(cmp, CmpOp::Eq);
            if let Some(inline_target) = StringView::try_new_inline(rhs) {
                let (head, tail) = (inline_target.head_u64(), inline_target.raw_tail());
                eval_rows(col, sel_in, raw_len, sel_out, |i| {
                    let sv = views[i];
                    (sv.head_u64() == head && sv.raw_tail() == tail) == want_eq
                });
            } else {
                eval_rows(col, sel_in, raw_len, sel_out, |i| {
                    views[i].eq_bytes(rhs, buffers) == want_eq
                });
            }
        }
        PredicateOp::Cmp(cmp, target) => {
            let Some(rhs) = scalar_as_bytes(target) else {
                return;
            };
            eval_rows(col, sel_in, raw_len, sel_out, |i| {
                eval_ord(views[i].as_bytes(buffers).cmp(rhs), *cmp)
            });
        }
        PredicateOp::Between {
            lo,
            hi,
            lo_inclusive,
            hi_inclusive,
        } => {
            let (Some(lo_b), Some(hi_b)) = (scalar_as_bytes(lo), scalar_as_bytes(hi)) else {
                return;
            };
            let (lo_op, hi_op) = bound_ops(*lo_inclusive, *hi_inclusive);
            eval_rows(col, sel_in, raw_len, sel_out, |i| {
                let b = views[i].as_bytes(buffers);
                eval_ord(b.cmp(lo_b), lo_op) && eval_ord(b.cmp(hi_b), hi_op)
            });
        }
        PredicateOp::InList(list) => {
            let targets: Vec<&[u8]> = list.iter().filter_map(scalar_as_bytes).collect();
            if !targets.is_empty() {
                eval_rows(col, sel_in, raw_len, sel_out, |i| {
                    targets.iter().any(|rhs| views[i].eq_bytes(rhs, buffers))
                });
            }
        }
        _ => {}
    }
}

fn cmp_scalar_exact(a: &ScalarValue, b: &ScalarValue) -> Option<Ordering> {
    cmp_stats_scalars(a, b).or_else(|| match (a, b) {
        (ScalarValue::Float64(fa), _) => scalar_as_decimal(b)
            .and_then(|(v, s)| cmp_decimal_vs_f64(v, s, *fa).map(Ordering::reverse)),
        (_, ScalarValue::Float64(fb)) => {
            scalar_as_decimal(a).and_then(|(v, s)| cmp_decimal_vs_f64(v, s, *fb))
        }
        _ => None,
    })
}

fn is_numeric_scalar(s: &ScalarValue) -> bool {
    matches!(s, ScalarValue::Float64(_)) || scalar_as_decimal(s).is_some()
}

fn eval_constant_scalar(value: &ScalarValue, op: &PredicateOp) -> bool {
    if value.is_null() {
        return matches!(op, PredicateOp::IsNull);
    }
    if value.is_absent() {
        return false;
    }
    match op {
        PredicateOp::IsNull => false,
        PredicateOp::IsNotNull => true,
        PredicateOp::Cmp(cmp, target) => {
            if is_numeric_scalar(value)
                && is_numeric_scalar(target)
                && (matches!(value, ScalarValue::Float64(f) if f.is_nan())
                    || matches!(target, ScalarValue::Float64(f) if f.is_nan()))
            {
                return matches!(cmp, CmpOp::Ne);
            }
            cmp_scalar_exact(value, target).is_some_and(|ord| eval_ord(ord, *cmp))
        }
        PredicateOp::Between {
            lo,
            hi,
            lo_inclusive,
            hi_inclusive,
        } => {
            let (lo_op, hi_op) = bound_ops(*lo_inclusive, *hi_inclusive);
            cmp_scalar_exact(value, lo).is_some_and(|o| eval_ord(o, lo_op))
                && cmp_scalar_exact(value, hi).is_some_and(|o| eval_ord(o, hi_op))
        }
        PredicateOp::InList(list) => list
            .iter()
            .any(|item| cmp_scalar_exact(value, item) == Some(Ordering::Equal)),
    }
}

fn dict_match_mask(
    values: &ColumnVector,
    buffers: &[BufferBacking<'_>],
    op: &PredicateOp,
) -> Vec<bool> {
    let mut dict_sel = Vec::new();
    eval_column_predicate(values, buffers, op, None, values.len(), &mut dict_sel);
    let mut dm = vec![false; values.len()];
    for idx in dict_sel {
        dm[idx as usize] = true;
    }
    dm
}

/// Evaluates `op` against `col`, appending every matching physical row index into `sel_out`
/// (clearing `sel_out` first).
pub fn eval_column_predicate(
    col: &ColumnVector,
    buffers: &[BufferBacking<'_>],
    op: &PredicateOp,
    sel_in: Option<&[u32]>,
    raw_len: usize,
    sel_out: &mut Vec<u32>,
) {
    sel_out.clear();
    if raw_len == 0 {
        return;
    }

    if matches!(op, PredicateOp::IsNull | PredicateOp::IsNotNull) {
        let want_null = matches!(op, PredicateOp::IsNull);
        match &col.data {
            ColumnData::Constant { value, .. } if value.is_null_or_absent() => {
                if want_null && value.is_null() {
                    if col.arrow_validity() == ArrowValidity::HasPlanar {
                        push_where(sel_in, raw_len, sel_out, |r| {
                            col.state_at(r) != State4::Error
                        });
                    } else {
                        push_all_rows(sel_in, raw_len, sel_out);
                    }
                }
                return;
            }
            ColumnData::Dictionary { keys, values } => {
                let dm = dict_match_mask(values, buffers, op);
                push_where(sel_in, raw_len, sel_out, |r| match col.state_at(r) {
                    State4::Valid => dm[keys[r] as usize],
                    st => want_null && st == State4::Null,
                });
                return;
            }
            ColumnData::Variant(d) => {
                push_where(sel_in, raw_len, sel_out, |r| match col.state_at(r) {
                    State4::Valid => {
                        let tag = d.tags[r];
                        let is_n = tag == UNION_TAG_NON_VALUE
                            || ((tag as usize) < d.children.len()
                                && d.children[tag as usize].state_at(d.offsets[r] as usize)
                                    == State4::Null);
                        is_n == want_null
                    }
                    st => want_null && st == State4::Null,
                });
                return;
            }
            _ => {}
        }

        match col.arrow_validity() {
            ArrowValidity::AllValid if !want_null => push_all_rows(sel_in, raw_len, sel_out),
            ArrowValidity::AllValid => {}
            ArrowValidity::Bitmap(bm) => {
                push_where(sel_in, raw_len, sel_out, |r| bm.is_valid(r) != want_null)
            }
            ArrowValidity::HasPlanar => {
                let want = if want_null {
                    State4::Null
                } else {
                    State4::Valid
                };
                push_where(sel_in, raw_len, sel_out, |r| col.state_at(r) == want);
            }
        }
        return;
    }

    if let LogicalType::Decimal { scale, .. } = col.logical_type
        && scale != 0
        && matches!(
            col.data,
            ColumnData::FlatI32(_) | ColumnData::FlatI64(_) | ColumnData::FlatI128(_)
        )
    {
        eval_rows(col, sel_in, raw_len, sel_out, |i| {
            eval_constant_scalar(&col.slice_row_typed_scalar(i, buffers), op)
        });
        return;
    }

    match &col.data {
        ColumnData::FlatI32(v) => eval_int_slice(v, col, op, sel_in, raw_len, sel_out),
        ColumnData::FlatI64(v) => eval_int_slice(v, col, op, sel_in, raw_len, sel_out),
        ColumnData::FlatI128(v) => eval_int_slice(v, col, op, sel_in, raw_len, sel_out),
        ColumnData::FlatF64(v) => eval_f64_slice(v, col, op, sel_in, raw_len, sel_out),
        ColumnData::FlatBool(v) => eval_bool_slice(v, col, op, sel_in, raw_len, sel_out),
        ColumnData::StringView(v) => {
            eval_string_view_slice(v, buffers, col, op, sel_in, raw_len, sel_out)
        }
        ColumnData::Dictionary { keys, values } => {
            let dm = dict_match_mask(values, buffers, op);
            if dm.iter().any(|&m| m) {
                eval_rows(col, sel_in, raw_len, sel_out, |i| dm[keys[i] as usize]);
            }
        }
        ColumnData::Constant { value, .. } => {
            if eval_constant_scalar(value, op) {
                eval_rows(col, sel_in, raw_len, sel_out, |_| true);
            }
        }
        ColumnData::Variant(d) => {
            eval_rows(col, sel_in, raw_len, sel_out, |i| {
                eval_constant_scalar(&d.slice_row_typed_scalar(i, buffers), op)
            });
        }
    }
}

#[inline]
fn push_all_rows(sel_in: Option<&[u32]>, raw_len: usize, sel_out: &mut Vec<u32>) {
    match sel_in {
        Some(sel) => sel_out.extend_from_slice(sel),
        None => sel_out.extend(0..raw_len as u32),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::columnar::{LogicalType, ValidityBitmap};
    use alloc::boxed::Box;
    use alloc::string::String;

    #[test]
    fn stats_pruning_soundness() {
        let (min, max) = (ScalarValue::Int64(10), ScalarValue::Int64(20));
        let may = |op, lo: &ScalarValue, hi: &ScalarValue, nulls, rows| {
            eval_stats_may_match(&ScanPredicate { col: 0, op }, lo, hi, nulls, rows)
        };
        assert!(may(
            PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Int64(15)),
            &min,
            &max,
            0,
            100
        ));
        assert!(!may(
            PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Int64(25)),
            &min,
            &max,
            0,
            100
        ));
        assert!(!may(
            PredicateOp::Cmp(CmpOp::Lt, ScalarValue::Int64(10)),
            &min,
            &max,
            0,
            100
        ));
        assert!(may(
            PredicateOp::Cmp(CmpOp::Le, ScalarValue::Int64(10)),
            &min,
            &max,
            0,
            100
        ));
        assert!(!may(
            PredicateOp::Cmp(CmpOp::Ne, ScalarValue::Int64(10)),
            &ScalarValue::Int64(10),
            &ScalarValue::Int64(10),
            0,
            100
        ));
        assert!(!may(
            PredicateOp::Between {
                lo: ScalarValue::Int64(21),
                hi: ScalarValue::Int64(30),
                lo_inclusive: true,
                hi_inclusive: true
            },
            &min,
            &max,
            0,
            100
        ));
        assert!(!may(PredicateOp::IsNull, &min, &max, 0, 100));
        assert!(!may(
            PredicateOp::IsNotNull,
            &ScalarValue::Null,
            &ScalarValue::Null,
            100,
            100
        ));
        assert!(!may(
            PredicateOp::InList(vec![ScalarValue::Int64(1), ScalarValue::Int64(99)]),
            &min,
            &max,
            0,
            100
        ));
        assert!(may(
            PredicateOp::InList(vec![ScalarValue::Int64(1), ScalarValue::Int64(20)]),
            &min,
            &max,
            0,
            100
        ));
        assert!(may(
            PredicateOp::Cmp(CmpOp::Ne, ScalarValue::Float64(5.0)),
            &ScalarValue::Float64(5.0),
            &ScalarValue::Float64(5.0),
            0,
            100
        ));
    }

    #[test]
    fn column_predicate_eval_across_types() {
        let mut out = Vec::new();
        let mut bm = ValidityBitmap::all_valid(5);
        bm.set_null(2);
        let col_i64 = ColumnVector::with_validity(
            LogicalType::Int64,
            ColumnData::FlatI64(vec![5, 15, 25, 35, 45]),
            Some(bm),
        );
        eval_column_predicate(
            &col_i64,
            &[],
            &PredicateOp::Between {
                lo: ScalarValue::Int64(15),
                hi: ScalarValue::Int64(45),
                lo_inclusive: true,
                hi_inclusive: false,
            },
            None,
            5,
            &mut out,
        );
        assert_eq!(out, vec![1, 3]);
        eval_column_predicate(&col_i64, &[], &PredicateOp::IsNull, None, 5, &mut out);
        assert_eq!(out, vec![2]);
        eval_column_predicate(
            &col_i64,
            &[],
            &PredicateOp::IsNotNull,
            Some(&[1, 2, 4]),
            5,
            &mut out,
        );
        assert_eq!(out, vec![1, 4]);

        let backing = b"long_string_value_alpha_long_string_value_beta";
        let bufs = [BufferBacking::Borrowed(backing)];
        let col_str = ColumnVector::new(
            LogicalType::Utf8,
            ColumnData::StringView(vec![
                StringView::new_inline(b"hi"),
                StringView::new_outline(&backing[0..23], 0, 0),
                StringView::new_inline(b"bye"),
                StringView::new_outline(&backing[24..46], 0, 24),
            ]),
        );
        eval_column_predicate(
            &col_str,
            &bufs,
            &PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Utf8(String::from("hi"))),
            None,
            4,
            &mut out,
        );
        assert_eq!(out, vec![0]);
        eval_column_predicate(
            &col_str,
            &bufs,
            &PredicateOp::InList(vec![
                ScalarValue::Utf8(String::from("bye")),
                ScalarValue::Utf8(String::from("long_string_value_beta")),
            ]),
            None,
            4,
            &mut out,
        );
        assert_eq!(out, vec![2, 3]);

        let dict_col = ColumnVector::new(
            LogicalType::Dict {
                key_bits: 32,
                value_type: Box::new(LogicalType::Utf8),
            },
            ColumnData::Dictionary {
                keys: vec![0, 1, 0, 2, 1],
                values: Box::new(ColumnVector::new(
                    LogicalType::Utf8,
                    ColumnData::StringView(vec![
                        StringView::new_inline(b"red"),
                        StringView::new_inline(b"green"),
                        StringView::new_inline(b"blue"),
                    ]),
                )),
            },
        );
        eval_column_predicate(
            &dict_col,
            &[],
            &PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Utf8(String::from("green"))),
            None,
            5,
            &mut out,
        );
        assert_eq!(out, vec![1, 4]);
    }
}
