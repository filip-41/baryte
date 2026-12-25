//! O(1)-amortized sliding window function evaluators (SWAG float sums, prefix integer sums,
//! monotonic-deque `MIN`/`MAX`, ranking, and `LAG`/`LEAD`).

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::ir::{CmpMode, FrameExclude, FrameKind, NullTreatment, WindowOp};
use crate::model::columnar::hash::f64_to_minmax_u64;
use crate::model::columnar::{
    ColumnData, ColumnVector, LogicalType, OwnedBatch, ScalarValue, ValidityBitmap, VariantRef,
};

use super::super::eval_ops::{extract_col_f64, extract_col_i128};
use super::super::sort::{
    cmp_col_non_null_with_mode, col_row_is_null, copy_non_null_row, flush_col_arena,
    push_default_slot, push_scalar_into_col_data, record_null_absent,
};
use super::super::{EngineError, unwrap_dict_type};
use super::frame::excluded_subranges;
use super::segtree::{MinMaxRowMonoid, SegmentTree, SumF64Monoid, WindowMonoid};
use super::sum_output_type;

fn scale_f64_pow10(mut v: f64, exp: i8) -> f64 {
    for _ in 0..exp.unsigned_abs() {
        if exp >= 0 {
            v *= 10.0;
        } else {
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
    macro_rules! coerce_int {
        ($t:ty, $var:ident) => {
            <$t>::try_from(to_i128().ok_or_else(bad)?)
                .map(ScalarValue::$var)
                .map_err(|_| ovf())
        };
    }
    match (unwrap_dict_type(ty), def) {
        (LogicalType::Bool, ScalarValue::Bool(_))
        | (LogicalType::Utf8, ScalarValue::Utf8(_))
        | (LogicalType::Binary, ScalarValue::Binary(_))
        | (LogicalType::Variant, _) => Ok(def.clone()),
        (LogicalType::Int32, d) if !matches!(d, ScalarValue::Date32(_)) => coerce_int!(i32, Int32),
        (LogicalType::Date32, d) if !matches!(d, ScalarValue::UInt64(_)) => {
            coerce_int!(i32, Date32)
        }
        (LogicalType::Int64, d) if !matches!(d, ScalarValue::Date32(_)) => coerce_int!(i64, Int64),
        (LogicalType::UInt64, d) if !matches!(d, ScalarValue::Date32(_)) => {
            coerce_int!(u64, UInt64)
        }
        (LogicalType::Timestamp64 { unit, tz_id }, _) => {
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
        (LogicalType::Decimal { precision, scale }, _) => {
            let (raw, src_scale) = match *def {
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
                _ if !matches!(def, ScalarValue::Date32(_)) => (to_i128().ok_or_else(bad)?, 0),
                _ => return Err(bad()),
            };
            Ok(ScalarValue::Decimal128 {
                value: rescale_decimal_checked(raw, src_scale, precision, scale)?,
                precision,
                scale,
            })
        }
        (LogicalType::Float64, _) => Ok(ScalarValue::Float64(match *def {
            ScalarValue::Float64(x) => x,
            ScalarValue::Decimal128 { value, scale, .. } => scale_f64_pow10(value as f64, -scale),
            _ if !matches!(def, ScalarValue::Date32(_)) => to_i128().ok_or_else(bad)? as f64,
            _ => return Err(bad()),
        })),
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

#[inline]
pub(super) fn finish_col_vec(
    dst: &mut ColumnVector<'static>,
    bm: Option<ValidityBitmap>,
    ab: Option<Box<ValidityBitmap>>,
    arena: &mut Vec<u8>,
) {
    let _ = flush_col_arena(&mut dst.data, arena, None);
    dst.set_validity_and_absent(
        bm.filter(|b| !b.all_are_valid()),
        ab.filter(|b| b.count_valid() > 0),
    );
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

/// Borrowed per-partition frame geometry shared across window evaluators.
#[derive(Clone, Copy)]
pub(super) struct PartitionFrame<'a> {
    pub(super) order: &'a [u32],
    pub(super) peer_start: &'a [usize],
    pub(super) peer_end: &'a [usize],
    pub(super) bounds: &'a [(usize, usize)],
    pub(super) kind: FrameKind,
    pub(super) exclude: FrameExclude,
}

impl<'a> PartitionFrame<'a> {
    #[inline]
    fn subranges(&self, i: usize, lo: usize, hi: usize) -> ([(usize, usize); 3], usize) {
        excluded_subranges(lo, hi, i, self.peer_start, self.peer_end, self.exclude)
    }

    #[inline]
    fn needs_segtree(&self) -> bool {
        self.kind != FrameKind::Rows || self.exclude != FrameExclude::NoOthers
    }
}

/// Evaluates one window function across a sorted partition slice `pf.order` (`0..pf.order.len()`).
pub(super) fn eval_op_on_partition(
    batch: &OwnedBatch,
    pf: PartitionFrame<'_>,
    cmp_mode: CmpMode,
    op: &WindowOp,
) -> Result<ColumnVector<'static>, EngineError> {
    let n = pf.order.len();
    let i64_col = |vals| {
        Ok(ColumnVector::new(
            LogicalType::Int64,
            ColumnData::FlatI64(vals),
        ))
    };
    match *op {
        WindowOp::RowNumber => i64_col((1..=n as i64).collect()),
        WindowOp::Rank => i64_col(pf.peer_start.iter().map(|&ps| (ps + 1) as i64).collect()),
        WindowOp::DenseRank => {
            let (mut vals, mut rank, mut last_ps) = (Vec::with_capacity(n), 0i64, usize::MAX);
            for &ps in pf.peer_start {
                if ps != last_ps {
                    rank += 1;
                    last_ps = ps;
                }
                vals.push(rank);
            }
            i64_col(vals)
        }
        WindowOp::PercentRank => {
            let denom = n.saturating_sub(1) as f64;
            let vals = pf
                .peer_start
                .iter()
                .map(|&ps| if n <= 1 { 0.0 } else { (ps as f64) / denom })
                .collect();
            Ok(ColumnVector::new(
                LogicalType::Float64,
                ColumnData::FlatF64(vals),
            ))
        }
        WindowOp::CumeDist => {
            let denom = n as f64;
            let vals = pf
                .peer_end
                .iter()
                .map(|&pe| ((pe + 1) as f64) / denom)
                .collect();
            Ok(ColumnVector::new(
                LogicalType::Float64,
                ColumnData::FlatF64(vals),
            ))
        }
        WindowOp::Lag {
            col,
            offset,
            ref default,
            null_treatment,
        }
        | WindowOp::Lead {
            col,
            offset,
            ref default,
            null_treatment,
        } => {
            let (col_vec, is_lag) = (&batch.columns[col], matches!(op, WindowOp::Lag { .. }));
            if null_treatment == NullTreatment::IgnoreNulls {
                let (nn_pos, nn_prefix) = build_non_null_index(col_vec, pf.order);
                emit_lag_lead_rows(col_vec, Some(pf.order), n, default.as_ref(), |i| {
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
            } else {
                eval_lag_lead_slice(
                    col_vec,
                    Some(pf.order),
                    n,
                    (0, n),
                    offset,
                    is_lag,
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
            eval_framed_value_op(&batch.columns[col], pf, null_treatment, pos)
        }
        WindowOp::CountStar | WindowOp::Count(_) => {
            let prefix = match *op {
                WindowOp::Count(col_idx) => {
                    let col = &batch.columns[col_idx];
                    let (mut p, mut acc) = (Vec::with_capacity(n + 1), 0i64);
                    p.push(0);
                    for &r in pf.order {
                        acc += i64::from(!col_row_is_null(col, r as usize));
                        p.push(acc);
                    }
                    Some(p)
                }
                _ => None,
            };
            i64_col(
                pf.bounds
                    .iter()
                    .enumerate()
                    .map(|(i, &(lo, hi))| {
                        let (subs, k) = pf.subranges(i, lo, hi);
                        subs[..k].iter().fold(0i64, |cnt, &(a, b)| {
                            cnt + prefix
                                .as_ref()
                                .map_or((b - a + 1) as i64, |p| p[b + 1] - p[a])
                        })
                    })
                    .collect(),
            )
        }
        WindowOp::Sum(c) | WindowOp::Avg(c) => {
            eval_framed_sum_or_avg(&batch.columns[c], pf, matches!(op, WindowOp::Avg(_)))
        }
        WindowOp::Min(c) | WindowOp::Max(c) => eval_framed_minmax(
            &batch.columns[c],
            pf,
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

fn eval_framed_value_op(
    col: &ColumnVector<'_>,
    pf: PartitionFrame<'_>,
    null_treatment: NullTreatment,
    pos: ValuePos,
) -> Result<ColumnVector<'static>, EngineError> {
    let n = pf.order.len();
    let mut dst = ColumnVector::new_empty(unwrap_dict_type(&col.logical_type), n);
    let (mut bm, mut ab, mut arena) = (None, None, Vec::new());
    let ignore = null_treatment == NullTreatment::IgnoreNulls;
    let (nn_pos, nn_prefix) = if ignore {
        build_non_null_index(col, pf.order)
    } else {
        (Vec::new(), Vec::new())
    };
    let sub_len = |a, b| {
        if ignore {
            nn_prefix[b + 1] - nn_prefix[a]
        } else {
            b - a + 1
        }
    };
    let pick_at = |a, off| {
        if ignore {
            nn_pos[nn_prefix[a] + off]
        } else {
            a + off
        }
    };

    for (i, &(lo, hi)) in pf.bounds.iter().enumerate() {
        let (subs, k) = pf.subranges(i, lo, hi);
        let picked = match pos {
            _ if k == 0 => None,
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
        };
        match picked {
            Some(oi) => copy_or_null_row(
                col,
                pf.order[oi] as usize,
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
    finish_col_vec(&mut dst, bm, ab, &mut arena);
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
    finish_col_vec(&mut dst, bm, ab, &mut arena);
    Ok(dst)
}

pub(super) fn eval_lag_lead_slice(
    col: &ColumnVector<'_>,
    full_order: Option<&[u32]>,
    n_total: usize,
    (start, end): (usize, usize),
    offset: usize,
    is_lag: bool,
    default: Option<&ScalarValue>,
) -> Result<ColumnVector<'static>, EngineError> {
    emit_lag_lead_rows(col, full_order, end - start, default, |dst_r| {
        let g = start + dst_r;
        if is_lag {
            g.checked_sub(offset)
        } else {
            let t = g.saturating_add(offset);
            (t < n_total).then_some(t)
        }
    })
}

/// Unified exact prefix-sum integer `SUM`/`AVG`, Segment-Tree `RANGE`/`GROUPS`/excluded float
/// `SUM`/`AVG`, or Two-Stack SWAG `ROWS` floating-point `SUM`/`AVG`.
fn eval_framed_sum_or_avg(
    col: &ColumnVector<'_>,
    pf: PartitionFrame<'_>,
    is_avg: bool,
) -> Result<ColumnVector<'static>, EngineError> {
    let n = pf.order.len();
    let out_ty = sum_output_type(&col.logical_type)?;
    let (mut bm, mut any_null) = (ValidityBitmap::all_valid(n), false);

    if matches!(out_ty, LogicalType::Float64) {
        let mut out = Vec::with_capacity(n);
        let read_f64 = |phys: usize| {
            (!col_row_is_null(col, phys))
                .then(|| extract_col_f64(col, phys))
                .flatten()
                .map_or((0.0, 0), |v| (v, 1))
        };
        let mut push_agg = |s: f64, cnt: u64| {
            if cnt == 0 {
                bm.set_null(out.len());
                any_null = true;
                out.push(0.0);
            } else {
                out.push(if is_avg { s / cnt as f64 } else { s });
            }
        };
        if pf.needs_segtree() {
            let tree =
                SegmentTree::build(SumF64Monoid, pf.order.iter().map(|&r| read_f64(r as usize)));
            for (i, &(lo, hi)) in pf.bounds.iter().enumerate() {
                let (subs, k) = pf.subranges(i, lo, hi);
                let acc = subs[..k].iter().fold((0.0f64, 0u64), |a, &(x, y)| {
                    SumF64Monoid.combine(&a, &tree.query(x, y))
                });
                push_agg(acc.0, acc.1);
            }
        } else {
            let add = |a: (f64, u64), b: (f64, u64)| (a.0 + b.0, a.1 + b.1);
            let mut swag = TwoStackSwag::with_capacity(0, (0.0f64, 0u64));
            let (mut cur_lo, mut cur_hi) = (0usize, 0usize);
            for &(lo, hi) in pf.bounds {
                if lo > hi {
                    push_agg(0.0, 0);
                    continue;
                }
                if lo < cur_lo || hi + 1 < cur_hi {
                    swag.clear();
                    (cur_lo, cur_hi) = (lo, lo);
                }
                while cur_hi <= hi {
                    swag.push_back(read_f64(pf.order[cur_hi] as usize), add);
                    cur_hi += 1;
                }
                while cur_lo < lo {
                    swag.pop_front(add);
                    cur_lo += 1;
                }
                let (s, cnt) = swag.query(add);
                push_agg(s, cnt);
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
    let (mut s, mut c, mut pref_overflow) = (0i128, 0u64, false);
    for &r in pf.order {
        let phys = r as usize;
        if !col_row_is_null(col, phys) {
            let v = extract_col_i128(col, phys)
                .ok_or(EngineError::TypeMismatch("SUM/AVG requires numeric column"))?;
            if !pref_overflow {
                match s.checked_add(v) {
                    Some(next) => s = next,
                    None => pref_overflow = true,
                }
            }
            c += 1;
        }
        pref_sum.push(s);
        pref_cnt.push(c);
    }

    macro_rules! emit_prefix {
        ($ty:expr, $var:ident, $zero:expr, |$sum:ident, $cnt:ident| $val:expr) => {{
            let mut out = Vec::with_capacity(n);
            for (i, &(lo, hi)) in pf.bounds.iter().enumerate() {
                let (subs, k) = pf.subranges(i, lo, hi);
                let (mut $sum, mut $cnt) = (0i128, 0u64);
                if pref_overflow {
                    for &(a, b) in &subs[..k] {
                        for &r in &pf.order[a..=b] {
                            let phys = r as usize;
                            if !col_row_is_null(col, phys) {
                                let v = extract_col_i128(col, phys).ok_or(
                                    EngineError::TypeMismatch("SUM/AVG requires numeric column"),
                                )?;
                                $sum = $sum.checked_add(v).ok_or(EngineError::Overflow)?;
                                $cnt += 1;
                            }
                        }
                    }
                } else {
                    for &(a, b) in &subs[..k] {
                        let part = pref_sum[b + 1]
                            .checked_sub(pref_sum[a])
                            .ok_or(EngineError::Overflow)?;
                        $sum = $sum.checked_add(part).ok_or(EngineError::Overflow)?;
                        $cnt += pref_cnt[b + 1] - pref_cnt[a];
                    }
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
fn eval_framed_minmax(
    col: &ColumnVector<'_>,
    pf: PartitionFrame<'_>,
    cmp_mode: CmpMode,
    is_max: bool,
) -> Result<ColumnVector<'static>, EngineError> {
    let n = pf.order.len();
    let mut dst = ColumnVector::new_empty(unwrap_dict_type(&col.logical_type), n);
    let (mut bm, mut any_null, mut str_arena) = (ValidityBitmap::all_valid(n), false, Vec::new());
    let mut emit_best = |i: usize, best: Option<usize>| {
        if let Some(p) = best {
            copy_non_null_row(col, p, &mut dst.data, &mut str_arena);
        } else {
            bm.set_null(i);
            any_null = true;
            push_default_slot(&mut dst.data);
        }
    };

    if pf.needs_segtree() {
        let mk = || MinMaxRowMonoid {
            col,
            cmp_mode,
            is_max,
        };
        let monoid = mk();
        let tree = SegmentTree::build(
            mk(),
            pf.order
                .iter()
                .map(|&r| (!col_row_is_null(col, r as usize)).then_some(r)),
        );
        for (i, &(lo, hi)) in pf.bounds.iter().enumerate() {
            let (subs, k) = pf.subranges(i, lo, hi);
            let best = subs[..k]
                .iter()
                .fold(None, |acc, &(a, b)| monoid.combine(&acc, &tree.query(a, b)));
            emit_best(i, best.map(|p| p as usize));
        }
    } else {
        let (mut deq, mut cur_hi, mut last_lo) =
            (VecDeque::<(usize, usize)>::new(), 0usize, 0usize);
        for (i, &(lo, hi)) in pf.bounds.iter().enumerate() {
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
                let phys = pf.order[cur_hi] as usize;
                if !col_row_is_null(col, phys) {
                    while deq.back().is_some_and(|&(_, bp)| {
                        let ord = cmp_window_val(col, phys, bp, cmp_mode);
                        if is_max {
                            ord != Ordering::Less
                        } else {
                            ord != Ordering::Greater
                        }
                    }) {
                        deq.pop_back();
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

    finish_col_vec(&mut dst, any_null.then_some(bm), None, &mut str_arena);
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
    cmp_col_non_null_with_mode(col, a, b, cmp_mode)
}

#[inline(always)]
fn run_bounded_f64<S>(
    vals: &[f64],
    (local_start, local_end): (usize, usize),
    (prec, foll): (usize, usize),
    mut st: S,
    on_push: impl Fn(&mut S, usize, f64),
    on_pop: impl Fn(&mut S, usize),
    on_emit: impl Fn(&S) -> f64,
) -> ColumnVector<'static> {
    let mut out = Vec::with_capacity(local_end - local_start);
    if foll == 0 {
        let warm_end = prec.saturating_add(1).min(local_end);
        for (i, &v) in vals[..warm_end].iter().enumerate() {
            on_push(&mut st, i, v);
            if i >= local_start {
                out.push(on_emit(&st));
            }
        }
        for (k, &v) in vals[warm_end..local_end].iter().enumerate() {
            let i = warm_end + k;
            on_push(&mut st, i, v);
            on_pop(&mut st, i - prec);
            if i >= local_start {
                out.push(on_emit(&st));
            }
        }
    } else {
        let mut cur_hi = 0usize;
        for i in 0..local_end {
            let hi = i.saturating_add(foll).min(vals.len() - 1);
            while cur_hi <= hi {
                on_push(&mut st, cur_hi, vals[cur_hi]);
                cur_hi += 1;
            }
            on_pop(&mut st, i.saturating_sub(prec));
            if i >= local_start {
                out.push(on_emit(&st));
            }
        }
    }
    ColumnVector::new(LogicalType::Float64, ColumnData::FlatF64(out))
}

/// Fast direct bounded `ROWS BETWEEN prec PRECEDING AND foll FOLLOWING` `SUM` on a contiguous
/// non-null `f64` halo slice, emitting only `local_start..local_end`.
pub(super) fn eval_bounded_f64_sum_direct(
    vals: &[f64],
    local: (usize, usize),
    span: (usize, usize),
) -> ColumnVector<'static> {
    let add = |a: f64, b: f64| a + b;
    let cap = span.0.saturating_add(span.1).min(4096) + 2;
    run_bounded_f64(
        vals,
        local,
        span,
        (TwoStackSwag::with_capacity(cap, 0.0f64), 0usize),
        |(swag, _), _, v| swag.push_back(v, add),
        |(swag, cur_lo), lo| {
            while *cur_lo < lo {
                swag.pop_front(add);
                *cur_lo += 1;
            }
        },
        |(swag, _)| swag.query(add),
    )
}

#[inline(always)]
fn eval_bounded_f64_minmax_with(
    vals: &[f64],
    local: (usize, usize),
    span: (usize, usize),
    pop_back: impl Fn(f64, f64) -> bool,
) -> ColumnVector<'static> {
    let cap = span.0.saturating_add(span.1).min(4096) + 2;
    run_bounded_f64(
        vals,
        local,
        span,
        VecDeque::<(u32, f64)>::with_capacity(cap),
        |deq, cur_hi, v| {
            while deq.back().is_some_and(|&(_, b)| pop_back(v, b)) {
                deq.pop_back();
            }
            deq.push_back((cur_hi as u32, v));
        },
        |deq, lo| {
            while deq.front().is_some_and(|&(fp, _)| (fp as usize) < lo) {
                deq.pop_front();
            }
        },
        |deq| deq.front().expect("non-empty bounded ROWS frame").1,
    )
}

/// Fast direct bounded `ROWS BETWEEN prec PRECEDING AND foll FOLLOWING` `MIN`/`MAX` on a
/// contiguous non-null `f64` halo slice, preserving exact `Sql3vl` / `JqTotalOrder` `NaN` order.
pub(super) fn eval_bounded_f64_minmax_direct(
    vals: &[f64],
    local: (usize, usize),
    span: (usize, usize),
    cmp_mode: CmpMode,
    is_max: bool,
) -> ColumnVector<'static> {
    match (cmp_mode == CmpMode::Sql3vl, is_max) {
        (true, true) => {
            eval_bounded_f64_minmax_with(vals, local, span, |v, b| v >= b || v.is_nan())
        }
        (true, false) => {
            eval_bounded_f64_minmax_with(vals, local, span, |v, b| v <= b || b.is_nan())
        }
        (false, true) => {
            eval_bounded_f64_minmax_with(vals, local, span, |v, b| v >= b || b.is_nan())
        }
        (false, false) => {
            eval_bounded_f64_minmax_with(vals, local, span, |v, b| v <= b || v.is_nan())
        }
    }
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
