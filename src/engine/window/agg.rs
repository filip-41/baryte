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
    match unwrap_dict_type(ty) {
        LogicalType::Bool => match def {
            ScalarValue::Bool(b) => Ok(ScalarValue::Bool(*b)),
            _ => Err(bad()),
        },
        LogicalType::Int32
        | LogicalType::Date32
        | LogicalType::Decimal {
            precision: 0..=9, ..
        } => match *def {
            ScalarValue::Int32(x) => Ok(ScalarValue::Int32(x)),
            ScalarValue::Int64(x) => i32::try_from(x)
                .map(ScalarValue::Int32)
                .map_err(|_| EngineError::TypeMismatch("LAG/LEAD default overflows Int32 column")),
            _ => Err(bad()),
        },
        LogicalType::Int64
        | LogicalType::Timestamp64 { .. }
        | LogicalType::Decimal {
            precision: 10..=18, ..
        } => match *def {
            ScalarValue::Int64(x) => Ok(ScalarValue::Int64(x)),
            ScalarValue::Int32(x) => Ok(ScalarValue::Int64(i64::from(x))),
            _ => Err(bad()),
        },
        LogicalType::UInt64 => match *def {
            ScalarValue::UInt64(x) => Ok(ScalarValue::UInt64(x)),
            ScalarValue::Int64(x) => u64::try_from(x)
                .map(ScalarValue::UInt64)
                .map_err(|_| EngineError::TypeMismatch("LAG/LEAD default negative for UInt64")),
            ScalarValue::Int32(x) => u64::try_from(x)
                .map(ScalarValue::UInt64)
                .map_err(|_| EngineError::TypeMismatch("LAG/LEAD default negative for UInt64")),
            _ => Err(bad()),
        },
        LogicalType::Decimal { .. } => match *def {
            ScalarValue::Int128(x) => Ok(ScalarValue::Int128(x)),
            ScalarValue::Int64(x) => Ok(ScalarValue::Int128(i128::from(x))),
            ScalarValue::Int32(x) => Ok(ScalarValue::Int128(i128::from(x))),
            _ => Err(bad()),
        },
        LogicalType::Float64 => match *def {
            ScalarValue::Float64(x) => Ok(ScalarValue::Float64(x)),
            ScalarValue::Int32(x) => Ok(ScalarValue::Float64(f64::from(x))),
            ScalarValue::Int64(x) => Ok(ScalarValue::Float64(x as f64)),
            _ => Err(bad()),
        },
        LogicalType::Utf8 => match def {
            ScalarValue::Utf8(s) => Ok(ScalarValue::Utf8(s.clone())),
            _ => Err(bad()),
        },
        LogicalType::Binary => match def {
            ScalarValue::Binary(b) => Ok(ScalarValue::Binary(b.clone())),
            _ => Err(bad()),
        },
        _ => Err(bad()),
    }
}

/// Two-Stack Sliding Window Aggregator (SWAG) for floating-point `(sum, count)` with O(1)
/// amortized push/pop and zero floating-point subtraction drift.
struct FloatSwag {
    front: Vec<(f64, u64)>,
    back: Vec<(f64, u64)>,
    back_agg: (f64, u64),
}

impl FloatSwag {
    fn new() -> Self {
        Self {
            front: Vec::new(),
            back: Vec::new(),
            back_agg: (0.0, 0),
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.front.clear();
        self.back.clear();
        self.back_agg = (0.0, 0);
    }

    #[inline]
    fn push_back(&mut self, val: Option<f64>) {
        let item = val.map_or((0.0, 0u64), |v| (v, 1u64));
        self.back.push(item);
        self.back_agg.0 += item.0;
        self.back_agg.1 += item.1;
    }

    #[inline]
    fn pop_front(&mut self) {
        if self.front.is_empty() {
            let mut acc = (0.0f64, 0u64);
            while let Some(item) = self.back.pop() {
                acc.0 += item.0;
                acc.1 += item.1;
                self.front.push(acc);
            }
            self.back_agg = (0.0, 0);
        }
        let _ = self.front.pop();
    }

    #[inline]
    fn query(&self) -> (f64, u64) {
        let f = self.front.last().copied().unwrap_or((0.0, 0));
        (f.0 + self.back_agg.0, f.1 + self.back_agg.1)
    }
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
        } => eval_framed_value_op(
            &batch.columns[*col],
            order,
            peer_start,
            peer_end,
            bounds,
            exclude,
            *null_treatment,
            ValuePos::First,
        ),
        WindowOp::LastValue {
            col,
            null_treatment,
        } => eval_framed_value_op(
            &batch.columns[*col],
            order,
            peer_start,
            peer_end,
            bounds,
            exclude,
            *null_treatment,
            ValuePos::Last,
        ),
        WindowOp::NthValue {
            col,
            n: nth,
            null_treatment,
        } => eval_framed_value_op(
            &batch.columns[*col],
            order,
            peer_start,
            peer_end,
            bounds,
            exclude,
            *null_treatment,
            ValuePos::Nth(*nth),
        ),
        WindowOp::CountStar => i64_col(
            bounds
                .iter()
                .enumerate()
                .map(|(i, &(lo, hi))| {
                    let (subs, k) = excluded_subranges(lo, hi, i, peer_start, peer_end, exclude);
                    let mut cnt = 0i64;
                    for &(a, b) in &subs[..k] {
                        cnt += (b - a + 1) as i64;
                    }
                    cnt
                })
                .collect(),
        ),
        WindowOp::Count(col_idx) => {
            let col = &batch.columns[*col_idx];
            let mut prefix = Vec::with_capacity(n + 1);
            prefix.push(0i64);
            let mut acc = 0i64;
            for &r in order {
                acc += i64::from(!col_row_is_null(col, r as usize));
                prefix.push(acc);
            }
            i64_col(
                bounds
                    .iter()
                    .enumerate()
                    .map(|(i, &(lo, hi))| {
                        let (subs, k) =
                            excluded_subranges(lo, hi, i, peer_start, peer_end, exclude);
                        let mut cnt = 0i64;
                        for &(a, b) in &subs[..k] {
                            cnt += prefix[b + 1] - prefix[a];
                        }
                        cnt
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
        let mut p = Vec::new();
        let mut pref = Vec::with_capacity(n + 1);
        pref.push(0usize);
        for (i, &r) in order.iter().enumerate() {
            if !col_row_is_null(col, r as usize) {
                p.push(i);
            }
            pref.push(p.len());
        }
        (p, pref)
    } else {
        (Vec::new(), Vec::new())
    };

    for (i, &(lo, hi)) in bounds.iter().enumerate() {
        let (subs, k) = excluded_subranges(lo, hi, i, peer_start, peer_end, exclude);
        let picked_ord_idx: Option<usize> = if k == 0 {
            None
        } else if null_treatment == NullTreatment::RespectNulls {
            match pos {
                ValuePos::First => Some(subs[0].0),
                ValuePos::Last => Some(subs[k - 1].1),
                ValuePos::Nth(0) => None,
                ValuePos::Nth(nth) => {
                    let mut rem = nth - 1;
                    let mut found = None;
                    for &(a, b) in &subs[..k] {
                        let len = b - a + 1;
                        if rem < len {
                            found = Some(a + rem);
                            break;
                        }
                        rem -= len;
                    }
                    found
                }
            }
        } else {
            match pos {
                ValuePos::First => subs[..k].iter().find_map(|&(a, b)| {
                    let c = nn_prefix[b + 1] - nn_prefix[a];
                    (c > 0).then(|| nn_pos[nn_prefix[a]])
                }),
                ValuePos::Last => subs[..k].iter().rev().find_map(|&(a, b)| {
                    let c = nn_prefix[b + 1] - nn_prefix[a];
                    (c > 0).then(|| nn_pos[nn_prefix[b + 1] - 1])
                }),
                ValuePos::Nth(0) => None,
                ValuePos::Nth(nth) => {
                    let mut rem = nth - 1;
                    let mut found = None;
                    for &(a, b) in &subs[..k] {
                        let c = nn_prefix[b + 1] - nn_prefix[a];
                        if rem < c {
                            found = Some(nn_pos[nn_prefix[a] + rem]);
                            break;
                        }
                        rem -= c;
                    }
                    found
                }
            }
        };

        match picked_ord_idx {
            Some(oi) => {
                let phys = order[oi] as usize;
                if col_row_is_null(col, phys) {
                    record_null_absent(col, phys, i, n, &mut bm, &mut ab);
                    push_default_slot(&mut dst.data);
                } else {
                    copy_non_null_row(col, phys, &mut dst.data, &mut arena);
                }
            }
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

fn eval_lag_lead_ignore_nulls(
    col: &ColumnVector<'_>,
    order: &[u32],
    offset: usize,
    is_lag: bool,
    default: Option<&ScalarValue>,
) -> Result<ColumnVector<'static>, EngineError> {
    let n = order.len();
    let ty = unwrap_dict_type(&col.logical_type);
    let coerced_default = default
        .map(|def| coerce_lag_lead_default(&ty, def))
        .transpose()?;
    let mut nn_pos = Vec::new();
    let mut nn_prefix = Vec::with_capacity(n + 1);
    nn_prefix.push(0usize);
    for (i, &r) in order.iter().enumerate() {
        if !col_row_is_null(col, r as usize) {
            nn_pos.push(i);
        }
        nn_prefix.push(nn_pos.len());
    }

    let mut dst = ColumnVector::new_empty(ty, n);
    let (mut bm, mut ab, mut arena) = (None, None, Vec::new());
    for i in 0..n {
        let target_ord = if offset == 0 {
            Some(i)
        } else if is_lag {
            let before = nn_prefix[i];
            before.checked_sub(offset).map(|k| nn_pos[k])
        } else {
            let after_start = nn_prefix[i + 1];
            let k = after_start.saturating_add(offset - 1);
            (k < nn_pos.len()).then(|| nn_pos[k])
        };
        match target_ord {
            Some(ti) => {
                let phys = order[ti] as usize;
                if col_row_is_null(col, phys) {
                    record_null_absent(col, phys, i, n, &mut bm, &mut ab);
                    push_default_slot(&mut dst.data);
                } else {
                    copy_non_null_row(col, phys, &mut dst.data, &mut arena);
                }
            }
            None => match coerced_default.as_ref() {
                Some(def) if !def.is_null_or_absent() => {
                    push_scalar_into_col_data(def, &mut dst.data, &mut arena);
                }
                def_opt => {
                    bm.get_or_insert_with(|| ValidityBitmap::all_valid(n))
                        .set_null(i);
                    if def_opt.is_some_and(ScalarValue::is_absent) {
                        ab.get_or_insert_with(|| Box::new(ValidityBitmap::all_null(n)))
                            .set_valid(i);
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
    let block_len = end - start;
    let ty = unwrap_dict_type(&col.logical_type);
    let coerced_default = default
        .map(|def| coerce_lag_lead_default(&ty, def))
        .transpose()?;
    let mut dst = ColumnVector::new_empty(ty, block_len);
    let (mut bm, mut ab, mut str_arena) = (None, None, Vec::new());
    for (dst_r, global_i) in (start..end).enumerate() {
        let target_idx = if is_lag {
            global_i.checked_sub(offset)
        } else {
            let t = global_i.saturating_add(offset);
            (t < n_total).then_some(t)
        };
        match target_idx {
            Some(ti) => {
                let phys = full_order.map_or(ti, |o| o[ti] as usize);
                if col_row_is_null(col, phys) {
                    record_null_absent(col, phys, dst_r, block_len, &mut bm, &mut ab);
                    push_default_slot(&mut dst.data);
                } else {
                    copy_non_null_row(col, phys, &mut dst.data, &mut str_arena);
                }
            }
            None => match coerced_default.as_ref() {
                Some(def) if !def.is_null_or_absent() => {
                    push_scalar_into_col_data(def, &mut dst.data, &mut str_arena);
                }
                def_opt => {
                    bm.get_or_insert_with(|| ValidityBitmap::all_valid(block_len))
                        .set_null(dst_r);
                    if def_opt.is_some_and(ScalarValue::is_absent) {
                        ab.get_or_insert_with(|| Box::new(ValidityBitmap::all_null(block_len)))
                            .set_valid(dst_r);
                    }
                    push_default_slot(&mut dst.data);
                }
            },
        }
    }

    let _ = flush_col_arena(&mut dst.data, &mut str_arena, None);
    dst.set_validity_and_absent(
        bm.filter(|b| !b.all_are_valid()),
        ab.filter(|b| b.count_valid() > 0),
    );
    Ok(dst)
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
            let mut swag = FloatSwag::new();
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
                    let v = (!col_row_is_null(col, r))
                        .then(|| extract_col_f64(col, r))
                        .flatten();
                    swag.push_back(v);
                    cur_hi += 1;
                }
                while cur_lo < lo {
                    swag.pop_front();
                    cur_lo += 1;
                }
                let (s, cnt) = swag.query();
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

/// Non-null Two-Stack SWAG specialized for `FlatF64` with zero `Option` wrapping.
struct NonNullFloatSwag {
    front: Vec<f64>,
    back: Vec<f64>,
    back_sum: f64,
}

impl NonNullFloatSwag {
    fn with_capacity(cap: usize) -> Self {
        Self {
            front: Vec::with_capacity(cap),
            back: Vec::with_capacity(cap),
            back_sum: 0.0,
        }
    }

    #[inline(always)]
    fn push_back(&mut self, v: f64) {
        self.back.push(v);
        self.back_sum += v;
    }

    #[inline(always)]
    fn pop_front(&mut self) {
        if self.front.is_empty() {
            let mut acc = 0.0f64;
            while let Some(v) = self.back.pop() {
                acc += v;
                self.front.push(acc);
            }
            self.back_sum = 0.0;
        }
        let _ = self.front.pop();
    }

    #[inline(always)]
    fn query(&self) -> f64 {
        self.front.last().copied().unwrap_or(0.0) + self.back_sum
    }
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
    let mut out = Vec::with_capacity(local_end - local_start);
    let mut swag = NonNullFloatSwag::with_capacity(prec.saturating_add(foll).min(4096) + 2);
    let (mut cur_lo, mut cur_hi) = (0usize, 0usize);
    macro_rules! run_swag {
        (|$idx:ident| $read:expr) => {
            for i in 0..local_end {
                let lo = i.saturating_sub(prec);
                let hi = i.saturating_add(foll).min(sub_len - 1);
                while cur_hi <= hi {
                    let $idx = cur_hi;
                    swag.push_back($read);
                    cur_hi += 1;
                }
                while cur_lo < lo {
                    swag.pop_front();
                    cur_lo += 1;
                }
                if i >= local_start {
                    out.push(swag.query());
                }
            }
        };
    }
    match order {
        None => {
            let slice = &vals[halo_start..halo_start + sub_len];
            run_swag!(|k| slice[k]);
        }
        Some(ord) => run_swag!(|k| vals[ord[k] as usize]),
    }
    ColumnVector::new(LogicalType::Float64, ColumnData::FlatF64(out))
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
    let mut out = Vec::with_capacity(local_end - local_start);
    let mut deq: VecDeque<(usize, u64, f64)> =
        VecDeque::with_capacity(prec.saturating_add(foll).min(4096) + 2);
    let mut cur_hi = 0usize;

    macro_rules! run_deq {
        (|$idx:ident| $read:expr) => {
            for i in 0..local_end {
                let lo = i.saturating_sub(prec);
                let hi = i.saturating_add(foll).min(sub_len - 1);
                while cur_hi <= hi {
                    let $idx = cur_hi;
                    let v = $read;
                    let k = match cmp_mode {
                        CmpMode::Sql3vl => f64_to_minmax_u64(v),
                        CmpMode::JqTotalOrder => f64_to_sortable_u64(v),
                    };
                    if is_max {
                        while deq.back().is_some_and(|&(_, bk, _)| k >= bk) {
                            deq.pop_back();
                        }
                    } else {
                        while deq.back().is_some_and(|&(_, bk, _)| k <= bk) {
                            deq.pop_back();
                        }
                    }
                    deq.push_back((cur_hi, k, v));
                    cur_hi += 1;
                }
                while deq.front().is_some_and(|&(fp, _, _)| fp < lo) {
                    deq.pop_front();
                }
                if i >= local_start {
                    out.push(deq.front().expect("non-empty bounded ROWS frame").2);
                }
            }
        };
    }
    match order {
        None => {
            let slice = &vals[halo_start..halo_start + sub_len];
            run_deq!(|k| slice[k]);
        }
        Some(ord) => run_deq!(|k| vals[ord[k] as usize]),
    }
    ColumnVector::new(LogicalType::Float64, ColumnData::FlatF64(out))
}
