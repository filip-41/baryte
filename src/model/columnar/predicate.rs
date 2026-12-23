//! Format-agnostic pushdown predicates, row-group/page statistics pruning, and tight column
//! predicate evaluation.
//!
//! Lives in `crate::model::columnar` so format readers (`crate::formats::csv`,
//! `crate::formats::parquet`) can evaluate pushed predicates directly without depending on
//! `crate::ir`.

use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use super::{BufferBacking, ColumnData, ColumnVector, ScalarValue, StringView};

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
        ScalarValue::Int32(v) => Some(i128::from(v)),
        ScalarValue::Int64(v) => Some(i128::from(v)),
        ScalarValue::Int128(v) => Some(v),
        _ => None,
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

/// Exact partial comparison for compatible non-null scalar statistics (returns `None` on
/// mismatched families or `NaN` so callers stay conservative).
fn cmp_stats_scalars(a: &ScalarValue, b: &ScalarValue) -> Option<Ordering> {
    match (a, b) {
        (ScalarValue::Bool(x), ScalarValue::Bool(y)) => Some(x.cmp(y)),
        (ScalarValue::Float64(x), ScalarValue::Float64(y)) => x.partial_cmp(y),
        (ScalarValue::Utf8(x), ScalarValue::Utf8(y)) => Some(x.as_bytes().cmp(y.as_bytes())),
        (ScalarValue::Binary(x), ScalarValue::Binary(y)) => Some(x.as_slice().cmp(y.as_slice())),
        _ => {
            if let (Some(x), Some(y)) = (scalar_as_i128(a), scalar_as_i128(b)) {
                Some(x.cmp(&y))
            } else {
                None
            }
        }
    }
}

/// Sound SQL three-valued logic (3VL) row-group / page-index statistics pruning test.
///
/// Evaluates `pred` under SQL 3VL semantics where comparisons against `NULL` produce unknown/false
/// (only [`PredicateOp::IsNull`] matches `NULL` values). Non-3VL dialects where `NULL` can satisfy
/// equality/inequality/ordering comparisons must keep such conjuncts in the residual filter rather
/// than pushing them here (see `crate::ir::extract_scan_predicates_for`).
///
/// Returns `false` **only** when the statistics `(min, max, null_count, row_count)` prove that no
/// row in the group can satisfy `pred`. Returns `true` whenever a match is possible or statistics
/// are missing, incompatible, or contain `NaN`.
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
    match &pred.op {
        PredicateOp::IsNull => null_count > 0,
        PredicateOp::IsNotNull => null_count < row_count,
        PredicateOp::Cmp(op, target) => {
            if null_count >= row_count || target.is_null() {
                return false;
            }
            if min.is_null() || max.is_null() {
                return true;
            }
            let (Some(min_cmp), Some(max_cmp)) = (
                cmp_stats_scalars(min, target),
                cmp_stats_scalars(max, target),
            ) else {
                return true;
            };
            match op {
                // min <= target <= max
                CmpOp::Eq => min_cmp != Ordering::Greater && max_cmp != Ordering::Less,
                // Cannot match only if min == max == target.
                // Parquet min/max statistics omit `NaN`, and `NaN != target` is true in IEEE-754,
                // so Float64 `!=` cannot be pruned solely from finite min/max bounds.
                CmpOp::Ne => {
                    if matches!(min, ScalarValue::Float64(_))
                        || matches!(max, ScalarValue::Float64(_))
                        || matches!(target, ScalarValue::Float64(_))
                    {
                        true
                    } else {
                        !(min_cmp == Ordering::Equal && max_cmp == Ordering::Equal)
                    }
                }
                // Some value < target requires min < target.
                CmpOp::Lt => min_cmp == Ordering::Less,
                // Some value <= target requires min <= target.
                CmpOp::Le => min_cmp != Ordering::Greater,
                // Some value > target requires max > target.
                CmpOp::Gt => max_cmp == Ordering::Greater,
                // Some value >= target requires max >= target.
                CmpOp::Ge => max_cmp != Ordering::Less,
            }
        }
        PredicateOp::Between {
            lo,
            hi,
            lo_inclusive,
            hi_inclusive,
        } => {
            if null_count >= row_count || lo.is_null() || hi.is_null() {
                return false;
            }
            if let Some(bound_ord) = cmp_stats_scalars(lo, hi) {
                match bound_ord {
                    Ordering::Greater => return false,
                    Ordering::Equal if !(*lo_inclusive && *hi_inclusive) => return false,
                    _ => {}
                }
            }
            if min.is_null() || max.is_null() {
                return true;
            }
            let (Some(max_vs_lo), Some(min_vs_hi)) =
                (cmp_stats_scalars(max, lo), cmp_stats_scalars(min, hi))
            else {
                return true;
            };
            let lo_ok = if *lo_inclusive {
                max_vs_lo != Ordering::Less
            } else {
                max_vs_lo == Ordering::Greater
            };
            let hi_ok = if *hi_inclusive {
                min_vs_hi != Ordering::Greater
            } else {
                min_vs_hi == Ordering::Less
            };
            lo_ok && hi_ok
        }
        PredicateOp::InList(list) => {
            if null_count >= row_count || list.is_empty() {
                return false;
            }
            if min.is_null() || max.is_null() {
                return list.iter().any(|v| !v.is_null());
            }
            for item in list {
                if item.is_null() {
                    continue;
                }
                match (cmp_stats_scalars(min, item), cmp_stats_scalars(max, item)) {
                    (Some(min_c), Some(max_c)) => {
                        if min_c != Ordering::Greater && max_c != Ordering::Less {
                            return true;
                        }
                    }
                    _ => return true,
                }
            }
            false
        }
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
fn eval_rows<F>(
    col: &ColumnVector,
    sel_in: Option<&[u32]>,
    raw_len: usize,
    sel_out: &mut Vec<u32>,
    mut pred: F,
) where
    F: FnMut(usize) -> bool,
{
    match (&col.validity, sel_in) {
        (None, None) => {
            for r in 0..raw_len {
                if pred(r) {
                    sel_out.push(r as u32);
                }
            }
        }
        (None, Some(sel)) => {
            for &r in sel {
                if pred(r as usize) {
                    sel_out.push(r);
                }
            }
        }
        (Some(bm), None) => {
            for r in 0..raw_len {
                if bm.is_valid(r) && pred(r) {
                    sel_out.push(r as u32);
                }
            }
        }
        (Some(bm), Some(sel)) => {
            for &r in sel {
                let idx = r as usize;
                if bm.is_valid(idx) && pred(idx) {
                    sel_out.push(r);
                }
            }
        }
    }
}

fn eval_int_slice<T>(
    vals: &[T],
    col: &ColumnVector,
    op: &PredicateOp,
    sel_in: Option<&[u32]>,
    raw_len: usize,
    sel_out: &mut Vec<u32>,
) where
    T: Copy + Into<i128>,
{
    match op {
        PredicateOp::Cmp(cmp, target) => {
            let Some(rhs) = scalar_as_i128(target) else {
                return;
            };
            eval_rows(col, sel_in, raw_len, sel_out, |i| {
                eval_ord(vals[i].into().cmp(&rhs), *cmp)
            });
        }
        PredicateOp::Between {
            lo,
            hi,
            lo_inclusive,
            hi_inclusive,
        } => {
            let (Some(lo_v), Some(hi_v)) = (scalar_as_i128(lo), scalar_as_i128(hi)) else {
                return;
            };
            let lo_inc = *lo_inclusive;
            let hi_inc = *hi_inclusive;
            eval_rows(col, sel_in, raw_len, sel_out, |i| {
                let v: i128 = vals[i].into();
                let ok_lo = if lo_inc { v >= lo_v } else { v > lo_v };
                let ok_hi = if hi_inc { v <= hi_v } else { v < hi_v };
                ok_lo && ok_hi
            });
        }
        PredicateOp::InList(list) => {
            let targets: Vec<i128> = list.iter().filter_map(scalar_as_i128).collect();
            if targets.is_empty() {
                return;
            }
            eval_rows(col, sel_in, raw_len, sel_out, |i| {
                let v: i128 = vals[i].into();
                targets.contains(&v)
            });
        }
        PredicateOp::IsNull | PredicateOp::IsNotNull => unreachable!(),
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
            let Some(rhs) = scalar_as_f64(target) else {
                return;
            };
            eval_rows(col, sel_in, raw_len, sel_out, |i| {
                eval_f64_cmp(vals[i], rhs, *cmp)
            });
        }
        PredicateOp::Between {
            lo,
            hi,
            lo_inclusive,
            hi_inclusive,
        } => {
            let (Some(lo_v), Some(hi_v)) = (scalar_as_f64(lo), scalar_as_f64(hi)) else {
                return;
            };
            let lo_inc = *lo_inclusive;
            let hi_inc = *hi_inclusive;
            eval_rows(col, sel_in, raw_len, sel_out, |i| {
                let v = vals[i];
                let ok_lo = if lo_inc { v >= lo_v } else { v > lo_v };
                let ok_hi = if hi_inc { v <= hi_v } else { v < hi_v };
                ok_lo && ok_hi
            });
        }
        PredicateOp::InList(list) => {
            let targets: Vec<f64> = list.iter().filter_map(scalar_as_f64).collect();
            if targets.is_empty() {
                return;
            }
            eval_rows(col, sel_in, raw_len, sel_out, |i| {
                let v = vals[i];
                targets.contains(&v)
            });
        }
        PredicateOp::IsNull | PredicateOp::IsNotNull => unreachable!(),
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
            let rhs = *rhs;
            eval_rows(col, sel_in, raw_len, sel_out, |i| {
                eval_ord((vals[i] != 0).cmp(&rhs), *cmp)
            });
        }
        PredicateOp::Between {
            lo: ScalarValue::Bool(lo_v),
            hi: ScalarValue::Bool(hi_v),
            lo_inclusive,
            hi_inclusive,
        } => {
            let (lo_u, hi_u, lo_inc, hi_inc) = (
                u8::from(*lo_v),
                u8::from(*hi_v),
                *lo_inclusive,
                *hi_inclusive,
            );
            eval_rows(col, sel_in, raw_len, sel_out, |i| {
                let v = u8::from(vals[i] != 0);
                let ok_lo = if lo_inc { v >= lo_u } else { v > lo_u };
                let ok_hi = if hi_inc { v <= hi_u } else { v < hi_u };
                ok_lo && ok_hi
            });
        }
        PredicateOp::InList(list) => {
            let mut has_false = false;
            let mut has_true = false;
            for item in list {
                if let ScalarValue::Bool(b) = item {
                    if *b {
                        has_true = true;
                    } else {
                        has_false = true;
                    }
                }
            }
            if !has_false && !has_true {
                return;
            }
            eval_rows(col, sel_in, raw_len, sel_out, |i| {
                if vals[i] != 0 { has_true } else { has_false }
            });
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
        PredicateOp::Cmp(CmpOp::Eq, target) => {
            let Some(rhs) = scalar_as_bytes(target) else {
                return;
            };
            if let Some(inline_target) = StringView::try_new_inline(rhs) {
                let head = inline_target.head_u64();
                let tail = inline_target.raw_tail();
                eval_rows(col, sel_in, raw_len, sel_out, |i| {
                    let sv = views[i];
                    sv.head_u64() == head && sv.raw_tail() == tail
                });
            } else {
                eval_rows(col, sel_in, raw_len, sel_out, |i| {
                    views[i].eq_bytes(rhs, buffers)
                });
            }
        }
        PredicateOp::Cmp(CmpOp::Ne, target) => {
            let Some(rhs) = scalar_as_bytes(target) else {
                return;
            };
            if let Some(inline_target) = StringView::try_new_inline(rhs) {
                let head = inline_target.head_u64();
                let tail = inline_target.raw_tail();
                eval_rows(col, sel_in, raw_len, sel_out, |i| {
                    let sv = views[i];
                    !(sv.head_u64() == head && sv.raw_tail() == tail)
                });
            } else {
                eval_rows(col, sel_in, raw_len, sel_out, |i| {
                    !views[i].eq_bytes(rhs, buffers)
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
            let lo_inc = *lo_inclusive;
            let hi_inc = *hi_inclusive;
            eval_rows(col, sel_in, raw_len, sel_out, |i| {
                let b = views[i].as_bytes(buffers);
                let ok_lo = if lo_inc { b >= lo_b } else { b > lo_b };
                let ok_hi = if hi_inc { b <= hi_b } else { b < hi_b };
                ok_lo && ok_hi
            });
        }
        PredicateOp::InList(list) => {
            let targets: Vec<&[u8]> = list.iter().filter_map(|s| scalar_as_bytes(s)).collect();
            if targets.is_empty() {
                return;
            }
            eval_rows(col, sel_in, raw_len, sel_out, |i| {
                let sv = views[i];
                targets.iter().any(|rhs| sv.eq_bytes(rhs, buffers))
            });
        }
        PredicateOp::IsNull | PredicateOp::IsNotNull => unreachable!(),
    }
}

fn eval_constant_scalar(value: &ScalarValue, op: &PredicateOp) -> bool {
    if value.is_null() {
        return matches!(op, PredicateOp::IsNull);
    }
    match op {
        PredicateOp::IsNull => false,
        PredicateOp::IsNotNull => true,
        PredicateOp::Cmp(cmp, target) => {
            if let (Some(a), Some(b)) = (scalar_as_f64(value), scalar_as_f64(target))
                && matches!(value, ScalarValue::Float64(_))
            {
                return eval_f64_cmp(a, b, *cmp);
            }
            cmp_stats_scalars(value, target).is_some_and(|ord| eval_ord(ord, *cmp))
        }
        PredicateOp::Between {
            lo,
            hi,
            lo_inclusive,
            hi_inclusive,
        } => {
            let ok_lo = cmp_stats_scalars(value, lo).is_some_and(|ord| {
                if *lo_inclusive {
                    ord != Ordering::Less
                } else {
                    ord == Ordering::Greater
                }
            });
            let ok_hi = cmp_stats_scalars(value, hi).is_some_and(|ord| {
                if *hi_inclusive {
                    ord != Ordering::Greater
                } else {
                    ord == Ordering::Less
                }
            });
            ok_lo && ok_hi
        }
        PredicateOp::InList(list) => list
            .iter()
            .any(|item| cmp_stats_scalars(value, item) == Some(Ordering::Equal)),
    }
}

/// Evaluates `op` against `col`, appending every matching physical row index into `sel_out`
/// (clearing `sel_out` first).
///
/// When `sel_in` is `Some`, only indices in `sel_in` are tested; when `None`, rows `0..raw_len`
/// are tested directly.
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

    // Handle IsNull / IsNotNull directly via validity (and Constant::Null / Dictionary null values).
    if matches!(op, PredicateOp::IsNull | PredicateOp::IsNotNull) {
        let want_null = matches!(op, PredicateOp::IsNull);
        match &col.data {
            ColumnData::Constant { value, .. } if value.is_null() => {
                if want_null {
                    push_all_rows(sel_in, raw_len, sel_out);
                }
                return;
            }
            ColumnData::Dictionary { keys, values } => {
                let mut dict_sel = Vec::new();
                eval_column_predicate(values, buffers, op, None, values.len(), &mut dict_sel);
                let mut dict_match = vec![false; values.len()];
                for idx in dict_sel {
                    dict_match[idx as usize] = true;
                }
                let check = |r: usize| -> bool {
                    if col.validity.as_ref().is_some_and(|bm| !bm.is_valid(r)) {
                        want_null
                    } else {
                        dict_match[keys[r] as usize]
                    }
                };
                match sel_in {
                    None => {
                        for r in 0..raw_len {
                            if check(r) {
                                sel_out.push(r as u32);
                            }
                        }
                    }
                    Some(sel) => {
                        for &r in sel {
                            if check(r as usize) {
                                sel_out.push(r);
                            }
                        }
                    }
                }
                return;
            }
            _ => {}
        }

        match (&col.validity, sel_in) {
            (None, _) => {
                if !want_null {
                    push_all_rows(sel_in, raw_len, sel_out);
                }
            }
            (Some(bm), None) => {
                for r in 0..raw_len {
                    if bm.is_valid(r) != want_null {
                        sel_out.push(r as u32);
                    }
                }
            }
            (Some(bm), Some(sel)) => {
                for &r in sel {
                    if bm.is_valid(r as usize) != want_null {
                        sel_out.push(r);
                    }
                }
            }
        }
        return;
    }

    match &col.data {
        ColumnData::FlatI32(vals) => eval_int_slice(vals, col, op, sel_in, raw_len, sel_out),
        ColumnData::FlatI64(vals) => eval_int_slice(vals, col, op, sel_in, raw_len, sel_out),
        ColumnData::FlatI128(vals) => eval_int_slice(vals, col, op, sel_in, raw_len, sel_out),
        ColumnData::FlatF64(vals) => eval_f64_slice(vals, col, op, sel_in, raw_len, sel_out),
        ColumnData::FlatBool(vals) => eval_bool_slice(vals, col, op, sel_in, raw_len, sel_out),
        ColumnData::StringView(views) => {
            eval_string_view_slice(views, buffers, col, op, sel_in, raw_len, sel_out)
        }
        ColumnData::Dictionary { keys, values } => {
            let mut dict_sel = Vec::new();
            eval_column_predicate(values, buffers, op, None, values.len(), &mut dict_sel);
            if dict_sel.is_empty() {
                return;
            }
            let mut dict_match = vec![false; values.len()];
            for idx in dict_sel {
                dict_match[idx as usize] = true;
            }
            eval_rows(col, sel_in, raw_len, sel_out, |i| {
                dict_match[keys[i] as usize]
            });
        }
        ColumnData::Constant { value, .. } => {
            if eval_constant_scalar(value, op) {
                eval_rows(col, sel_in, raw_len, sel_out, |_| true);
            }
        }
    }
}

#[inline]
fn push_all_rows(sel_in: Option<&[u32]>, raw_len: usize, sel_out: &mut Vec<u32>) {
    match sel_in {
        Some(sel) => sel_out.extend_from_slice(sel),
        None => {
            sel_out.reserve(raw_len);
            for r in 0..raw_len {
                sel_out.push(r as u32);
            }
        }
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
        let min = ScalarValue::Int64(10);
        let max = ScalarValue::Int64(20);

        assert!(eval_stats_may_match(
            &ScanPredicate {
                col: 0,
                op: PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Int64(15)),
            },
            &min,
            &max,
            0,
            100
        ));
        assert!(!eval_stats_may_match(
            &ScanPredicate {
                col: 0,
                op: PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Int64(25)),
            },
            &min,
            &max,
            0,
            100
        ));
        assert!(!eval_stats_may_match(
            &ScanPredicate {
                col: 0,
                op: PredicateOp::Cmp(CmpOp::Lt, ScalarValue::Int64(10)),
            },
            &min,
            &max,
            0,
            100
        ));
        assert!(eval_stats_may_match(
            &ScanPredicate {
                col: 0,
                op: PredicateOp::Cmp(CmpOp::Le, ScalarValue::Int64(10)),
            },
            &min,
            &max,
            0,
            100
        ));
        assert!(!eval_stats_may_match(
            &ScanPredicate {
                col: 0,
                op: PredicateOp::Cmp(CmpOp::Ne, ScalarValue::Int64(10)),
            },
            &ScalarValue::Int64(10),
            &ScalarValue::Int64(10),
            0,
            100
        ));
        assert!(!eval_stats_may_match(
            &ScanPredicate {
                col: 0,
                op: PredicateOp::Between {
                    lo: ScalarValue::Int64(21),
                    hi: ScalarValue::Int64(30),
                    lo_inclusive: true,
                    hi_inclusive: true,
                },
            },
            &min,
            &max,
            0,
            100
        ));
        assert!(!eval_stats_may_match(
            &ScanPredicate {
                col: 0,
                op: PredicateOp::IsNull,
            },
            &min,
            &max,
            0,
            100
        ));
        assert!(!eval_stats_may_match(
            &ScanPredicate {
                col: 0,
                op: PredicateOp::IsNotNull,
            },
            &ScalarValue::Null,
            &ScalarValue::Null,
            100,
            100
        ));
        assert!(!eval_stats_may_match(
            &ScanPredicate {
                col: 0,
                op: PredicateOp::InList(vec![ScalarValue::Int64(1), ScalarValue::Int64(99)]),
            },
            &min,
            &max,
            0,
            100
        ));
        assert!(eval_stats_may_match(
            &ScanPredicate {
                col: 0,
                op: PredicateOp::InList(vec![ScalarValue::Int64(1), ScalarValue::Int64(20)]),
            },
            &min,
            &max,
            0,
            100
        ));
        // Float64 `!=` must not prune even when `min == max == target` because NaN is omitted
        // from Parquet min/max statistics and satisfies `NaN != 5.0`.
        assert!(eval_stats_may_match(
            &ScanPredicate {
                col: 0,
                op: PredicateOp::Cmp(CmpOp::Ne, ScalarValue::Float64(5.0)),
            },
            &ScalarValue::Float64(5.0),
            &ScalarValue::Float64(5.0),
            0,
            100
        ));
    }

    #[test]
    fn column_predicate_eval_across_types() {
        let mut out = Vec::new();

        // FlatI64 with null row.
        let mut bm = ValidityBitmap::all_valid(5);
        bm.set_null(2);
        let col_i64 = ColumnVector {
            logical_type: LogicalType::Int64,
            data: ColumnData::FlatI64(vec![5, 15, 25, 35, 45]),
            validity: Some(bm),
        };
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

        // StringView inline + out-of-line.
        let backing = b"long_string_value_alpha_long_string_value_beta";
        let bufs = [BufferBacking::Borrowed(backing)];
        let col_str = ColumnVector {
            logical_type: LogicalType::Utf8,
            data: ColumnData::StringView(vec![
                StringView::new_inline(b"hi"),
                StringView::new_outline(&backing[0..23], 0, 0),
                StringView::new_inline(b"bye"),
                StringView::new_outline(&backing[24..46], 0, 24),
            ]),
            validity: None,
        };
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

        // Dictionary-encoded column.
        let dict_col = ColumnVector {
            logical_type: LogicalType::Dict {
                key_bits: 32,
                value_type: Box::new(LogicalType::Utf8),
            },
            data: ColumnData::Dictionary {
                keys: vec![0, 1, 0, 2, 1],
                values: Box::new(ColumnVector {
                    logical_type: LogicalType::Utf8,
                    data: ColumnData::StringView(vec![
                        StringView::new_inline(b"red"),
                        StringView::new_inline(b"green"),
                        StringView::new_inline(b"blue"),
                    ]),
                    validity: None,
                }),
            },
            validity: None,
        };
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
