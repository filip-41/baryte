//! O(1)-amortized sliding window function evaluators (SWAG float sums, prefix integer sums,
//! monotonic-deque `MIN`/`MAX`, ranking, and `LAG`/`LEAD`).

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::ir::{CmpMode, FrameExclude, FrameKind, NullTreatment, WindowOp};
use crate::model::columnar::hash::{f64_to_minmax_u64, f64_to_sortable_u64};
use crate::model::columnar::{
    ColumnData, ColumnVector, LogicalType, OwnedBatch, ScalarValue, ValidityBitmap, VariantRef,
};

use super::super::eval_ops::{extract_col_f64, extract_col_i128};
use super::super::sort::{
    cmp_col_non_null, col_row_is_null, copy_non_null_row, flush_col_arena, push_default_slot,
    push_scalar_into_col_data, record_null_absent,
};
use super::super::{EngineError, unwrap_dict_type};
use super::frame::excluded_subranges;
use super::segtree::{MinMaxRowMonoid, SegmentTree, SumF64Monoid, WindowMonoid};
use super::sum_output_type;

fn scale_f64_pow10(mut v: f64, exp: i8) -> f64 {
    if exp >= 0 {
        for _ in 0..exp {
            v *= 10.0;
        }
    } else {
        for _ in 0..(-i32::from(exp)) {
            v /= 10.0;
        }
    }
    v
}

fn rescale_decimal_checked(
    val: i128,
    src_scale: i8,
    dst_precision: u8,
    dst_scale: i8,
) -> Result<i128, EngineError> {
    let diff = i32::from(dst_scale) - i32::from(src_scale);
    let scaled = if diff == 0 {
        val
    } else if diff > 0 {
        val.checked_mul(
            10i128
                .checked_pow(diff as u32)
                .ok_or(EngineError::Overflow)?,
        )
        .ok_or(EngineError::Overflow)?
    } else if let Some(factor) = 10i128.checked_pow((-diff) as u32) {
        let (q, r) = (val / factor, val % factor);
        if r.unsigned_abs().saturating_mul(2) >= factor as u128 {
            q.checked_add(if val >= 0 { 1 } else { -1 })
                .ok_or(EngineError::Overflow)?
        } else {
            q
        }
    } else {
        0
    };
    if dst_precision <= 38
        && let Some(limit) = 10i128.checked_pow(u32::from(dst_precision))
        && scaled.unsigned_abs() >= limit as u128
    {
        return Err(EngineError::Overflow);
    }
    if (dst_precision <= 9 && i32::try_from(scaled).is_err())
        || (dst_precision <= 18 && i64::try_from(scaled).is_err())
    {
        return Err(EngineError::Overflow);
    }
    Ok(scaled)
}

/// Validates and coerces a `LAG`/`LEAD` default scalar against the target column's [`LogicalType`].
pub(super) fn coerce_lag_lead_default(
    ty: &LogicalType,
    def: &ScalarValue,
) -> Result<ScalarValue, EngineError> {
    if def.is_null() {
        return Ok(ScalarValue::Null);
    }
    let bad = || {
        EngineError::TypeMismatch("LAG/LEAD default scalar is incompatible with target column type")
    };
    let ovf = || EngineError::TypeMismatch("LAG/LEAD default overflows target column");
    let to_i128 = || match *def {
        ScalarValue::Int32(x) | ScalarValue::Date32(x) => Some(i128::from(x)),
        ScalarValue::Int64(x) => Some(i128::from(x)),
        ScalarValue::UInt64(x) => Some(i128::from(x)),
        _ => None,
    };
    match unwrap_dict_type(ty) {
        LogicalType::Bool => match def {
            ScalarValue::Bool(b) => Ok(ScalarValue::Bool(*b)),
            _ => Err(bad()),
        },
        LogicalType::Int32 if !matches!(def, ScalarValue::Date32(_)) => {
            let v = to_i128().ok_or_else(bad)?;
            i32::try_from(v).map(ScalarValue::Int32).map_err(|_| ovf())
        }
        LogicalType::Date32 if !matches!(def, ScalarValue::UInt64(_)) => {
            let v = to_i128().ok_or_else(bad)?;
            i32::try_from(v).map(ScalarValue::Date32).map_err(|_| ovf())
        }
        LogicalType::Int64 if !matches!(def, ScalarValue::Date32(_)) => {
            let v = to_i128().ok_or_else(bad)?;
            i64::try_from(v).map(ScalarValue::Int64).map_err(|_| ovf())
        }
        LogicalType::UInt64 if !matches!(def, ScalarValue::Date32(_)) => {
            let v = to_i128().ok_or_else(bad)?;
            u64::try_from(v).map(ScalarValue::UInt64).map_err(|_| ovf())
        }
        LogicalType::Timestamp64 { unit, tz_id } => {
            let ticks = match *def {
                ScalarValue::Timestamp64 {
                    ticks,
                    unit: src_unit,
                    ..
                } => src_unit
                    .convert_ticks(ticks, unit)
                    .ok_or(EngineError::Overflow)?,
                ScalarValue::Int64(t) => t,
                ScalarValue::Int32(x) => i64::from(x),
                _ => return Err(bad()),
            };
            Ok(ScalarValue::Timestamp64 { ticks, tz_id, unit })
        }
        LogicalType::Decimal { precision, scale } => {
            let (raw, src_scale) = match *def {
                ScalarValue::Int32(x) => (i128::from(x), 0),
                ScalarValue::Int64(x) => (i128::from(x), 0),
                ScalarValue::UInt64(x) => (i128::from(x), 0),
                ScalarValue::Int128(x) => (x, 0),
                ScalarValue::Decimal128 {
                    value, scale: s, ..
                } => (value, s),
                ScalarValue::Float64(f) => {
                    let s = scale_f64_pow10(f, scale);
                    let r = if s >= 0.0 { s + 0.5 } else { s - 0.5 };
                    if !s.is_finite() || r <= (i128::MIN as f64) || r >= (i128::MAX as f64) {
                        return Err(EngineError::Overflow);
                    }
                    (r as i128, scale)
                }
                _ => return Err(bad()),
            };
            let value = rescale_decimal_checked(raw, src_scale, precision, scale)?;
            Ok(ScalarValue::Decimal128 {
                value,
                precision,
                scale,
            })
        }
        LogicalType::Float64 => {
            let v = match *def {
                ScalarValue::Float64(x) => x,
                ScalarValue::Int32(x) => f64::from(x),
                ScalarValue::Int64(x) => x as f64,
                ScalarValue::UInt64(x) => x as f64,
                ScalarValue::Decimal128 { value, scale, .. } => {
                    scale_f64_pow10(value as f64, -scale)
                }
                _ => return Err(bad()),
            };
            Ok(ScalarValue::Float64(v))
        }
        LogicalType::Utf8 => match def {
            ScalarValue::Utf8(s) => Ok(ScalarValue::Utf8(s.clone())),
            _ => Err(bad()),
        },
        LogicalType::Binary => match def {
            ScalarValue::Binary(b) => Ok(ScalarValue::Binary(b.clone())),
            _ => Err(bad()),
        },
        LogicalType::Variant => Ok(def.clone()),
        _ => Err(bad()),
    }
}

/// Two-Stack Sliding Window Aggregator (SWAG) with O(1) amortized push/pop and zero
/// floating-point subtraction drift.
struct TwoStackSwag<T: Copy> {
    front: Vec<T>,
    back: Vec<T>,
    back_agg: T,
    identity: T,
}

impl<T: Copy> TwoStackSwag<T> {
    fn with_capacity(cap: usize, identity: T) -> Self {
        Self {
            front: Vec::with_capacity(cap),
            back: Vec::with_capacity(cap),
            back_agg: identity,
            identity,
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.front.clear();
        self.back.clear();
        self.back_agg = self.identity;
    }

    #[inline(always)]
    fn push_back(&mut self, item: T, add: impl Fn(T, T) -> T) {
        self.back.push(item);
        self.back_agg = add(self.back_agg, item);
    }

    #[inline(always)]
    fn pop_front(&mut self, add: impl Fn(T, T) -> T) {
        if self.front.is_empty() {
            let mut acc = self.identity;
            while let Some(item) = self.back.pop() {
                acc = add(acc, item);
                self.front.push(acc);
            }
            self.back_agg = self.identity;
        }
        let _ = self.front.pop();
    }

    #[inline(always)]
    fn query(&self, add: impl Fn(T, T) -> T) -> T {
        add(
            self.front.last().copied().unwrap_or(self.identity),
            self.back_agg,
        )
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) fn copy_or_null_row(
    col: &ColumnVector<'_>,
    phys: usize,
    dst_r: usize,
    len: usize,
    dst: &mut ColumnData<'static>,
    bm: &mut Option<ValidityBitmap>,
    ab: &mut Option<Box<ValidityBitmap>>,
    arena: &mut Vec<u8>,
) {
    if col_row_is_null(col, phys) {
        record_null_absent(col, phys, dst_r, len, bm, ab);
        push_default_slot(dst);
    } else {
        copy_non_null_row(col, phys, dst, arena);
    }
}

fn build_non_null_index(col: &ColumnVector<'_>, order: &[u32]) -> (Vec<usize>, Vec<usize>) {
    let mut pos = Vec::new();
    let mut prefix = Vec::with_capacity(order.len() + 1);
    prefix.push(0usize);
    for (i, &r) in order.iter().enumerate() {
        if !col_row_is_null(col, r as usize) {
            pos.push(i);
        }
        prefix.push(pos.len());
    }
    (pos, prefix)
}

/// Evaluates one window function across a sorted partition slice `order` (`0..order.len()`).
#[allow(clippy::too_many_arguments)]
pub(super) fn eval_op_on_partition(
    batch: &OwnedBatch,
    order: &[u32],
    peer_start: &[usize],
    peer_end: &[usize],
    bounds: &[(usize, usize)],
    frame_kind: FrameKind,
    exclude: FrameExclude,
    cmp_mode: CmpMode,
    op: &WindowOp,
) -> Result<ColumnVector<'static>, EngineError> {
    let n = order.len();
    let i64_col = |vals: Vec<i64>| {
        Ok(ColumnVector::new(
            LogicalType::Int64,
            ColumnData::FlatI64(vals),
        ))
    };
    match op {
        WindowOp::RowNumber => i64_col((1..=n as i64).collect()),
        WindowOp::Rank => i64_col(peer_start.iter().map(|&ps| (ps + 1) as i64).collect()),
        WindowOp::DenseRank => {
            let (mut vals, mut rank, mut last_ps) = (Vec::with_capacity(n), 0i64, usize::MAX);
            for &ps in peer_start {
                if ps != last_ps {
                    rank += 1;
                    last_ps = ps;
                }
                vals.push(rank);
            }
            i64_col(vals)
        }
        WindowOp::Lag {
            col,
            offset,
            default,
            null_treatment,
        }
        | WindowOp::Lead {
            col,
            offset,
            default,
            null_treatment,
        } => {
            if *null_treatment == NullTreatment::IgnoreNulls {
                eval_lag_lead_ignore_nulls(
                    &batch.columns[*col],
                    order,
                    *offset,
                    matches!(op, WindowOp::Lag { .. }),
                    default.as_ref(),
                )
            } else {
                eval_lag_lead_slice(
                    &batch.columns[*col],
                    Some(order),
                    n,
                    0,
                    n,
                    *offset,
                    matches!(op, WindowOp::Lag { .. }),
                    default.as_ref(),
                )
            }
        }
        WindowOp::FirstValue {
            col,
            null_treatment,
        }
        | WindowOp::LastValue {
            col,
            null_treatment,
        }
        | WindowOp::NthValue {
            col,
            null_treatment,
            ..
        } => {
            let pos = match *op {
                WindowOp::FirstValue { .. } => ValuePos::First,
                WindowOp::LastValue { .. } => ValuePos::Last,
                WindowOp::NthValue { n: nth, .. } => ValuePos::Nth(nth),
                _ => unreachable!(),
            };
            eval_framed_value_op(
                &batch.columns[*col],
                order,
                peer_start,
                peer_end,
                bounds,
                exclude,
                *null_treatment,
                pos,
            )
        }
        WindowOp::CountStar | WindowOp::Count(_) => {
            let prefix = if let WindowOp::Count(col_idx) = *op {
                let col = &batch.columns[col_idx];
                let mut p = Vec::with_capacity(n + 1);
                p.push(0i64);
                let mut acc = 0i64;
                for &r in order {
                    acc += i64::from(!col_row_is_null(col, r as usize));
                    p.push(acc);
                }
                Some(p)
            } else {
                None
            };
            i64_col(
                bounds
                    .iter()
                    .enumerate()
                    .map(|(i, &(lo, hi))| {
                        let (subs, k) =
                            excluded_subranges(lo, hi, i, peer_start, peer_end, exclude);
                        subs[..k].iter().fold(0i64, |cnt, &(a, b)| {
                            cnt + prefix
                                .as_ref()
                                .map_or((b - a + 1) as i64, |p| p[b + 1] - p[a])
                        })
                    })
                    .collect(),
            )
        }
        WindowOp::Sum(col_idx) | WindowOp::Avg(col_idx) => eval_framed_sum_or_avg(
            &batch.columns[*col_idx],
            order,
            peer_start,
            peer_end,
            bounds,
            frame_kind,
            exclude,
            matches!(op, WindowOp::Avg(_)),
        ),
        WindowOp::Min(col_idx) | WindowOp::Max(col_idx) => eval_framed_minmax(
            &batch.columns[*col_idx],
            order,
            peer_start,
            peer_end,
            bounds,
            frame_kind,
            exclude,
            cmp_mode,
            matches!(op, WindowOp::Max(_)),
        ),
    }
}

#[derive(Clone, Copy)]
enum ValuePos {
    First,
    Last,
    Nth(usize),
}

#[allow(clippy::too_many_arguments)]
fn eval_framed_value_op(
    col: &ColumnVector<'_>,
    order: &[u32],
    peer_start: &[usize],
    peer_end: &[usize],
    bounds: &[(usize, usize)],
    exclude: FrameExclude,
    null_treatment: NullTreatment,
    pos: ValuePos,
) -> Result<ColumnVector<'static>, EngineError> {
    let n = order.len();
    let ty = unwrap_dict_type(&col.logical_type);
    let mut dst = ColumnVector::new_empty(ty, n);
    let (mut bm, mut ab, mut arena) = (None, None, Vec::new());

    let (nn_pos, nn_prefix) = if null_treatment == NullTreatment::IgnoreNulls {
        build_non_null_index(col, order)
    } else {
        (Vec::new(), Vec::new())
    };
    let ignore = null_treatment == NullTreatment::IgnoreNulls;
    let sub_len = |a: usize, b: usize| {
        if ignore {
            nn_prefix[b + 1] - nn_prefix[a]
        } else {
            b - a + 1
        }
    };
    let pick_at = |a: usize, off: usize| {
        if ignore {
            nn_pos[nn_prefix[a] + off]
        } else {
            a + off
        }
    };

    for (i, &(lo, hi)) in bounds.iter().enumerate() {
        let (subs, k) = excluded_subranges(lo, hi, i, peer_start, peer_end, exclude);
        let picked_ord_idx = if k == 0 {
            None
        } else {
            match pos {
                ValuePos::First => subs[..k]
                    .iter()
                    .find_map(|&(a, b)| (sub_len(a, b) > 0).then(|| pick_at(a, 0))),
                ValuePos::Last => subs[..k].iter().rev().find_map(|&(a, b)| {
                    let c = sub_len(a, b);
                    (c > 0).then(|| pick_at(a, c - 1))
                }),
                ValuePos::Nth(0) => None,
                ValuePos::Nth(nth) => {
                    let mut rem = nth - 1;
                    subs[..k].iter().find_map(|&(a, b)| {
                        let c = sub_len(a, b);
                        if rem < c {
                            Some(pick_at(a, rem))
                        } else {
                            rem -= c;
                            None
                        }
                    })
                }
            }
        };

        match picked_ord_idx {
            Some(oi) => copy_or_null_row(
                col,
                order[oi] as usize,
                i,
                n,
                &mut dst.data,
                &mut bm,
                &mut ab,
                &mut arena,
            ),
            None => {
                bm.get_or_insert_with(|| ValidityBitmap::all_valid(n))
                    .set_null(i);
                push_default_slot(&mut dst.data);
            }
        }
    }

    let _ = flush_col_arena(&mut dst.data, &mut arena, None);
    dst.set_validity_and_absent(
        bm.filter(|b| !b.all_are_valid()),
        ab.filter(|b| b.count_valid() > 0),
    );
    Ok(dst)
}

fn emit_lag_lead_rows(
    col: &ColumnVector<'_>,
    full_order: Option<&[u32]>,
    len: usize,
    default: Option<&ScalarValue>,
    mut target_at: impl FnMut(usize) -> Option<usize>,
) -> Result<ColumnVector<'static>, EngineError> {
    let ty = unwrap_dict_type(&col.logical_type);
    let coerced_default = default
        .map(|def| coerce_lag_lead_default(&ty, def))
        .transpose()?;
    let mut dst = ColumnVector::new_empty(ty, len);
    let (mut bm, mut ab, mut arena) = (None, None, Vec::new());
    for dst_r in 0..len {
        match target_at(dst_r) {
            Some(ti) => copy_or_null_row(
                col,
                full_order.map_or(ti, |o| o[ti] as usize),
                dst_r,
                len,
                &mut dst.data,
                &mut bm,
                &mut ab,
                &mut arena,
            ),
            None => match coerced_default.as_ref() {
                Some(def) if !def.is_null_or_absent() => {
                    push_scalar_into_col_data(def, &mut dst.data, &mut arena);
                }
                def_opt => {
                    bm.get_or_insert_with(|| ValidityBitmap::all_valid(len))
                        .set_null(dst_r);
                    if def_opt.is_some_and(ScalarValue::is_absent) {
                        ab.get_or_insert_with(|| Box::new(ValidityBitmap::all_null(len)))
                            .set_valid(dst_r);
                    }
                    push_default_slot(&mut dst.data);
                }
            },
        }
    }
    let _ = flush_col_arena(&mut dst.data, &mut arena, None);
    dst.set_validity_and_absent(
        bm.filter(|b| !b.all_are_valid()),
        ab.filter(|b| b.count_valid() > 0),
    );
    Ok(dst)
}

fn eval_lag_lead_ignore_nulls(
    col: &ColumnVector<'_>,
    order: &[u32],
    offset: usize,
    is_lag: bool,
    default: Option<&ScalarValue>,
) -> Result<ColumnVector<'static>, EngineError> {
    let (nn_pos, nn_prefix) = build_non_null_index(col, order);
    emit_lag_lead_rows(col, Some(order), order.len(), default, |i| {
        if offset == 0 {
            Some(i)
        } else if is_lag {
            nn_prefix[i].checked_sub(offset).map(|k| nn_pos[k])
        } else {
            nn_pos
                .get(nn_prefix[i + 1].saturating_add(offset - 1))
                .copied()
        }
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_lag_lead_slice(
    col: &ColumnVector<'_>,
    full_order: Option<&[u32]>,
    n_total: usize,
    start: usize,
    end: usize,
    offset: usize,
    is_lag: bool,
    default: Option<&ScalarValue>,
) -> Result<ColumnVector<'static>, EngineError> {
    emit_lag_lead_rows(col, full_order, end - start, default, |dst_r| {
        let global_i = start + dst_r;
        if is_lag {
            global_i.checked_sub(offset)
        } else {
            let t = global_i.saturating_add(offset);
            (t < n_total).then_some(t)
        }
    })
}

/// Unified exact prefix-sum integer `SUM`/`AVG`, Segment-Tree `RANGE`/`GROUPS`/excluded float
/// `SUM`/`AVG`, or Two-Stack SWAG `ROWS` floating-point `SUM`/`AVG`.
#[allow(clippy::too_many_arguments)]
fn eval_framed_sum_or_avg(
    col: &ColumnVector<'_>,
    order: &[u32],
    peer_start: &[usize],
    peer_end: &[usize],
    bounds: &[(usize, usize)],
    frame_kind: FrameKind,
    exclude: FrameExclude,
    is_avg: bool,
) -> Result<ColumnVector<'static>, EngineError> {
    let n = order.len();
    let out_ty = sum_output_type(&col.logical_type)?;
    let mut bm = ValidityBitmap::all_valid(n);
    let mut any_null = false;

    if matches!(out_ty, LogicalType::Float64) {
        let mut out = Vec::with_capacity(n);
        let push_agg =
            |s: f64, cnt: u64, out: &mut Vec<f64>, bm: &mut ValidityBitmap, any: &mut bool| {
                if cnt == 0 {
                    bm.set_null(out.len());
                    *any = true;
                    out.push(0.0);
                } else {
                    out.push(if is_avg { s / cnt as f64 } else { s });
                }
            };
        if frame_kind != FrameKind::Rows || exclude != FrameExclude::NoOthers {
            let tree = SegmentTree::build(
                SumF64Monoid,
                order.iter().map(|&r| {
                    let phys = r as usize;
                    (!col_row_is_null(col, phys))
                        .then(|| extract_col_f64(col, phys))
                        .flatten()
                        .map_or((0.0, 0), |v| (v, 1))
                }),
            );
            for (i, &(lo, hi)) in bounds.iter().enumerate() {
                let (subs, k) = excluded_subranges(lo, hi, i, peer_start, peer_end, exclude);
                let mut acc = (0.0f64, 0u64);
                for &(a, b) in &subs[..k] {
                    let q = tree.query(a, b);
                    acc = SumF64Monoid.combine(&acc, &q);
                }
                push_agg(acc.0, acc.1, &mut out, &mut bm, &mut any_null);
            }
        } else {
            let add = |a: (f64, u64), b: (f64, u64)| (a.0 + b.0, a.1 + b.1);
            let mut swag = TwoStackSwag::with_capacity(0, (0.0f64, 0u64));
            let (mut cur_lo, mut cur_hi) = (0usize, 0usize);
            for &(lo, hi) in bounds {
                if lo > hi {
                    push_agg(0.0, 0, &mut out, &mut bm, &mut any_null);
                    continue;
                }
                if lo < cur_lo || hi + 1 < cur_hi {
                    swag.clear();
                    cur_lo = lo;
                    cur_hi = lo;
                }
                while cur_hi <= hi {
                    let r = order[cur_hi] as usize;
                    let item = (!col_row_is_null(col, r))
                        .then(|| extract_col_f64(col, r))
                        .flatten()
                        .map_or((0.0, 0), |v| (v, 1));
                    swag.push_back(item, add);
                    cur_hi += 1;
                }
                while cur_lo < lo {
                    swag.pop_front(add);
                    cur_lo += 1;
                }
                let (s, cnt) = swag.query(add);
                push_agg(s, cnt, &mut out, &mut bm, &mut any_null);
            }
        }
        return Ok(ColumnVector::with_validity(
            LogicalType::Float64,
            ColumnData::FlatF64(out),
            any_null.then_some(bm),
        ));
    }

    let (mut pref_sum, mut pref_cnt) = (Vec::with_capacity(n + 1), Vec::with_capacity(n + 1));
    pref_sum.push(0i128);
    pref_cnt.push(0u64);
    let (mut s, mut c) = (0i128, 0u64);
    for &r in order {
        let phys = r as usize;
        if !col_row_is_null(col, phys) {
            s = s.wrapping_add(
                extract_col_i128(col, phys)
                    .ok_or(EngineError::TypeMismatch("SUM/AVG requires numeric column"))?,
            );
            c += 1;
        }
        pref_sum.push(s);
        pref_cnt.push(c);
    }

    macro_rules! emit_prefix {
        ($ty:expr, $var:ident, $zero:expr, |$sum:ident, $cnt:ident| $val:expr) => {{
            let mut out = Vec::with_capacity(n);
            for (i, &(lo, hi)) in bounds.iter().enumerate() {
                let (subs, k) = excluded_subranges(lo, hi, i, peer_start, peer_end, exclude);
                let (mut $sum, mut $cnt) = (0i128, 0u64);
                for &(a, b) in &subs[..k] {
                    $sum = $sum.wrapping_add(pref_sum[b + 1].wrapping_sub(pref_sum[a]));
                    $cnt += pref_cnt[b + 1] - pref_cnt[a];
                }
                if $cnt == 0 {
                    bm.set_null(i);
                    any_null = true;
                    out.push($zero);
                } else {
                    out.push($val);
                }
            }
            Ok(ColumnVector::with_validity(
                $ty,
                ColumnData::$var(out),
                any_null.then_some(bm),
            ))
        }};
    }
    let scale = match out_ty {
        LogicalType::Decimal { scale, .. } => scale,
        _ => 0,
    };
    if is_avg {
        emit_prefix!(LogicalType::Float64, FlatF64, 0.0, |sum, cnt| {
            super::super::eval_ops::decimal_to_f64(sum, scale) / cnt as f64
        })
    } else {
        emit_prefix!(out_ty, FlatI128, 0, |sum, _cnt| sum)
    }
}

/// Segment-Tree `RANGE`/`GROUPS`/excluded `MIN`/`MAX` or monotonic deque `ROWS` `MIN`/`MAX`.
#[allow(clippy::too_many_arguments)]
fn eval_framed_minmax(
    col: &ColumnVector<'_>,
    order: &[u32],
    peer_start: &[usize],
    peer_end: &[usize],
    bounds: &[(usize, usize)],
    frame_kind: FrameKind,
    exclude: FrameExclude,
    cmp_mode: CmpMode,
    is_max: bool,
) -> Result<ColumnVector<'static>, EngineError> {
    let n = order.len();
    let mut dst = ColumnVector::new_empty(unwrap_dict_type(&col.logical_type), n);
    let mut bm = ValidityBitmap::all_valid(n);
    let (mut any_null, mut str_arena) = (false, Vec::new());
    let mut emit_best = |i: usize, best: Option<usize>| {
        if let Some(p) = best {
            copy_non_null_row(col, p, &mut dst.data, &mut str_arena);
        } else {
            bm.set_null(i);
            any_null = true;
            push_default_slot(&mut dst.data);
        }
    };

    if frame_kind != FrameKind::Rows || exclude != FrameExclude::NoOthers {
        let monoid = MinMaxRowMonoid {
            col,
            cmp_mode,
            is_max,
        };
        let tree = SegmentTree::build(
            MinMaxRowMonoid {
                col,
                cmp_mode,
                is_max,
            },
            order
                .iter()
                .map(|&r| (!col_row_is_null(col, r as usize)).then_some(r)),
        );
        for (i, &(lo, hi)) in bounds.iter().enumerate() {
            let (subs, k) = excluded_subranges(lo, hi, i, peer_start, peer_end, exclude);
            let mut best = None;
            for &(a, b) in &subs[..k] {
                let q = tree.query(a, b);
                best = monoid.combine(&best, &q);
            }
            emit_best(i, best.map(|p| p as usize));
        }
    } else {
        let mut deq: VecDeque<(usize, usize)> = VecDeque::new();
        let (mut cur_hi, mut last_lo) = (0usize, 0usize);
        for (i, &(lo, hi)) in bounds.iter().enumerate() {
            if lo > hi {
                emit_best(i, None);
                continue;
            }
            if lo < last_lo || hi + 1 < cur_hi {
                deq.clear();
                cur_hi = lo;
            }
            last_lo = lo;
            while cur_hi <= hi {
                let phys = order[cur_hi] as usize;
                if !col_row_is_null(col, phys) {
                    while let Some(&(_, back_phys)) = deq.back() {
                        let ord = cmp_window_val(col, phys, back_phys, cmp_mode);
                        if if is_max {
                            ord != Ordering::Less
                        } else {
                            ord != Ordering::Greater
                        } {
                            deq.pop_back();
                        } else {
                            break;
                        }
                    }
                    deq.push_back((cur_hi, phys));
                }
                cur_hi += 1;
            }
            while deq.front().is_some_and(|&(pos, _)| pos < lo) {
                deq.pop_front();
            }
            emit_best(i, deq.front().map(|&(_, p)| p));
        }
    }

    let _ = flush_col_arena(&mut dst.data, &mut str_arena, None);
    dst.set_arrow_validity(any_null.then_some(bm));
    Ok(dst)
}

#[inline]
pub(super) fn cmp_window_val(
    col: &ColumnVector<'_>,
    a: usize,
    b: usize,
    cmp_mode: CmpMode,
) -> Ordering {
    if cmp_mode == CmpMode::Sql3vl {
        match &col.data {
            ColumnData::FlatF64(v) => {
                return f64_to_minmax_u64(v[a]).cmp(&f64_to_minmax_u64(v[b]));
            }
            ColumnData::Variant(vc) => {
                return vc
                    .value_ref(a)
                    .unwrap_or(VariantRef::Null)
                    .cmp_sql_minmax(&vc.value_ref(b).unwrap_or(VariantRef::Null));
            }
            ColumnData::Dictionary { keys, values } => {
                return cmp_window_val(values, keys.get(a), keys.get(b), cmp_mode);
            }
            _ => {}
        }
    }
    cmp_col_non_null(col, a, b)
}

macro_rules! eval_bounded_f64_loop {
    ($sub_len:expr, $local_start:expr, $local_end:expr, $prec:expr, $foll:expr, $read:expr, |$k:ident, $val:ident| $init:stmt; $on_push:expr; $on_pop:expr; $on_emit:expr) => {{
        let mut out = Vec::with_capacity($local_end - $local_start);
        $init
        let mut cur_hi = 0usize;
        for i in 0..$local_end {
            let lo = i.saturating_sub($prec);
            let hi = i.saturating_add($foll).min($sub_len - 1);
            while cur_hi <= hi {
                let ($k, $val) = (cur_hi, ($read)(cur_hi));
                $on_push;
                cur_hi += 1;
            }
            ($on_pop)(lo);
            if i >= $local_start {
                out.push($on_emit);
            }
        }
        ColumnVector::new(LogicalType::Float64, ColumnData::FlatF64(out))
    }};
}

macro_rules! eval_bounded_f64 {
    ($vals:expr, $order:expr, $halo_start:expr, $sub_len:expr, $local_start:expr, $local_end:expr, $prec:expr, $foll:expr, |$k:ident, $val:ident| $init:stmt; $on_push:expr; $on_pop:expr; $on_emit:expr) => {{
        match $order {
            None => {
                let s = &$vals[$halo_start..$halo_start + $sub_len];
                eval_bounded_f64_loop!(
                    $sub_len, $local_start, $local_end, $prec, $foll, |k: usize| s[k],
                    |$k, $val| $init; $on_push; $on_pop; $on_emit
                )
            }
            Some(ord) => eval_bounded_f64_loop!(
                $sub_len, $local_start, $local_end, $prec, $foll, |k: usize| $vals[ord[k] as usize],
                |$k, $val| $init; $on_push; $on_pop; $on_emit
            ),
        }
    }};
}

/// Fast direct bounded `ROWS BETWEEN prec PRECEDING AND foll FOLLOWING` `SUM` on non-null
/// `FlatF64`, avoiding `bounds` allocation and emitting only `local_start..local_end`.
#[allow(clippy::too_many_arguments)]
pub(super) fn eval_bounded_f64_sum_direct(
    vals: &[f64],
    order: Option<&[u32]>,
    halo_start: usize,
    sub_len: usize,
    local_start: usize,
    local_end: usize,
    prec: usize,
    foll: usize,
) -> ColumnVector<'static> {
    let add = |a: f64, b: f64| a + b;
    let cap = prec.saturating_add(foll).min(4096) + 2;
    eval_bounded_f64!(
        vals, order, halo_start, sub_len, local_start, local_end, prec, foll,
        |_k, v|
        let (mut swag, mut cur_lo) = (TwoStackSwag::with_capacity(cap, 0.0f64), 0usize);
        swag.push_back(v, add);
        |lo: usize| while cur_lo < lo { swag.pop_front(add); cur_lo += 1; };
        swag.query(add)
    )
}

/// Fast direct bounded `ROWS BETWEEN prec PRECEDING AND foll FOLLOWING` `MIN`/`MAX` on non-null
/// `FlatF64`, using canonical `f64_to_sortable_u64` / `f64_to_minmax_u64` ordering.
#[allow(clippy::too_many_arguments)]
pub(super) fn eval_bounded_f64_minmax_direct(
    vals: &[f64],
    order: Option<&[u32]>,
    halo_start: usize,
    sub_len: usize,
    local_start: usize,
    local_end: usize,
    prec: usize,
    foll: usize,
    cmp_mode: CmpMode,
    is_max: bool,
) -> ColumnVector<'static> {
    let cap = prec.saturating_add(foll).min(4096) + 2;
    eval_bounded_f64!(
        vals, order, halo_start, sub_len, local_start, local_end, prec, foll,
        |cur_hi, v|
        let mut deq: VecDeque<(usize, u64, f64)> = VecDeque::with_capacity(cap);
        {
            let k = match cmp_mode {
                CmpMode::Sql3vl => f64_to_minmax_u64(v),
                CmpMode::JqTotalOrder => f64_to_sortable_u64(v),
            };
            while deq.back().is_some_and(|&(_, bk, _)| if is_max { k >= bk } else { k <= bk }) {
                deq.pop_back();
            }
            deq.push_back((cur_hi, k, v));
        };
        |lo: usize| while deq.front().is_some_and(|&(fp, _, _)| fp < lo) { deq.pop_front(); };
        deq.front().expect("non-empty bounded ROWS frame").2
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::columnar::{TimeUnit, VARIANT_EMPTY_METADATA, variant_enc};

    #[test]
    fn coerce_lag_lead_default_handles_decimal_temporal_and_variant() {
        let d10_2 = LogicalType::Decimal {
            precision: 10,
            scale: 2,
        };
        let dec = |v| ScalarValue::Decimal128 {
            value: v,
            precision: 10,
            scale: 2,
        };
        assert_eq!(
            coerce_lag_lead_default(&d10_2, &ScalarValue::Int32(5)).unwrap(),
            dec(500)
        );
        assert_eq!(
            coerce_lag_lead_default(
                &d10_2,
                &ScalarValue::Decimal128 {
                    value: 15,
                    precision: 5,
                    scale: 1
                }
            )
            .unwrap(),
            dec(150)
        );
        assert_eq!(
            coerce_lag_lead_default(&d10_2, &ScalarValue::Float64(1.25)).unwrap(),
            dec(125)
        );
        assert!(matches!(
            coerce_lag_lead_default(
                &LogicalType::Decimal {
                    precision: 4,
                    scale: 2
                },
                &ScalarValue::Int32(100)
            ),
            Err(EngineError::Overflow)
        ));
        assert_eq!(
            coerce_lag_lead_default(&LogicalType::Date32, &ScalarValue::Date32(19_500)).unwrap(),
            ScalarValue::Date32(19_500)
        );
        assert_eq!(
            coerce_lag_lead_default(
                &LogicalType::Timestamp64 {
                    unit: TimeUnit::Microsecond,
                    tz_id: 1
                },
                &ScalarValue::Timestamp64 {
                    ticks: 5,
                    unit: TimeUnit::Second,
                    tz_id: 0
                }
            )
            .unwrap(),
            ScalarValue::Timestamp64 {
                ticks: 5_000_000,
                unit: TimeUnit::Microsecond,
                tz_id: 1
            }
        );
        assert_eq!(
            coerce_lag_lead_default(
                &LogicalType::Timestamp64 {
                    unit: TimeUnit::Second,
                    tz_id: 0
                },
                &ScalarValue::Timestamp64 {
                    ticks: -1,
                    unit: TimeUnit::Millisecond,
                    tz_id: 0
                }
            )
            .unwrap(),
            ScalarValue::Timestamp64 {
                ticks: -1,
                unit: TimeUnit::Second,
                tz_id: 0
            }
        );
        let mut vbuf = Vec::new();
        variant_enc::encode_str(&mut vbuf, b"fallback");
        let v_def = ScalarValue::variant(&VARIANT_EMPTY_METADATA, &vbuf);
        assert_eq!(
            coerce_lag_lead_default(&LogicalType::Variant, &v_def).unwrap(),
            v_def
        );
        assert_eq!(
            coerce_lag_lead_default(&LogicalType::Variant, &ScalarValue::Int64(42)).unwrap(),
            ScalarValue::Int64(42)
        );
    }
}
