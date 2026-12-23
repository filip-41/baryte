//! O(1)-amortized sliding window function evaluators (SWAG float sums, prefix integer sums,
//! monotonic-deque `MIN`/`MAX`, ranking, and `LAG`/`LEAD`).

use alloc::collections::VecDeque;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::ir::{CmpMode, SortKey, WindowOp};
use crate::model::columnar::hash::f64_to_minmax_u64;
use crate::model::columnar::{
    BufferBacking, ColumnData, ColumnVector, LogicalType, OwnedBatch, ScalarValue, ValidityBitmap,
};

use super::super::sort::{
    cmp_scalars, col_row_is_null, copy_non_null_row_with_buf_idx, push_default_slot,
    push_scalar_into_col_data_with_buf_idx,
};
use super::super::{EngineError, unwrap_dict_type};
use super::sum_output_type;

/// Validates and coerces a `LAG`/`LEAD` default scalar against the target column's [`LogicalType`].
pub(super) fn coerce_lag_lead_default(
    ty: &LogicalType,
    def: &ScalarValue,
) -> Result<ScalarValue, EngineError> {
    if def.is_null() {
        return Ok(ScalarValue::Null);
    }
    let base = unwrap_dict_type(ty);
    match (&base, def) {
        (LogicalType::Bool, ScalarValue::Bool(b)) => Ok(ScalarValue::Bool(*b)),
        (
            LogicalType::Int32
            | LogicalType::Date32
            | LogicalType::Decimal {
                precision: 0..=9, ..
            },
            ScalarValue::Int32(x),
        ) => Ok(ScalarValue::Int32(*x)),
        (
            LogicalType::Int32
            | LogicalType::Date32
            | LogicalType::Decimal {
                precision: 0..=9, ..
            },
            ScalarValue::Int64(x),
        ) => i32::try_from(*x)
            .map(ScalarValue::Int32)
            .map_err(|_| EngineError::TypeMismatch("LAG/LEAD default overflows Int32 column")),
        (
            LogicalType::Int64
            | LogicalType::Timestamp64 { .. }
            | LogicalType::Decimal {
                precision: 10..=18, ..
            },
            ScalarValue::Int64(x),
        ) => Ok(ScalarValue::Int64(*x)),
        (
            LogicalType::Int64
            | LogicalType::Timestamp64 { .. }
            | LogicalType::Decimal {
                precision: 10..=18, ..
            },
            ScalarValue::Int32(x),
        ) => Ok(ScalarValue::Int64(i64::from(*x))),
        (LogicalType::Decimal { precision, .. }, ScalarValue::Int128(x)) if *precision > 18 => {
            Ok(ScalarValue::Int128(*x))
        }
        (LogicalType::Decimal { precision, .. }, ScalarValue::Int64(x)) if *precision > 18 => {
            Ok(ScalarValue::Int128(i128::from(*x)))
        }
        (LogicalType::Decimal { precision, .. }, ScalarValue::Int32(x)) if *precision > 18 => {
            Ok(ScalarValue::Int128(i128::from(*x)))
        }
        (LogicalType::Float64, ScalarValue::Float64(x)) => Ok(ScalarValue::Float64(*x)),
        (LogicalType::Float64, ScalarValue::Int32(x)) => Ok(ScalarValue::Float64(f64::from(*x))),
        (LogicalType::Float64, ScalarValue::Int64(x)) => Ok(ScalarValue::Float64(*x as f64)),
        (LogicalType::Utf8, ScalarValue::Utf8(s)) => Ok(ScalarValue::Utf8(s.clone())),
        (LogicalType::Binary, ScalarValue::Binary(b)) => Ok(ScalarValue::Binary(b.clone())),
        _ => Err(EngineError::TypeMismatch(
            "LAG/LEAD default scalar is incompatible with target column type",
        )),
    }
}

/// DuckDB-compatible `MIN`/`MAX` scalar comparison (`-inf < finite < +inf < NaN`).
#[inline]
pub(super) fn cmp_minmax_scalars(a: &ScalarValue, b: &ScalarValue) -> Ordering {
    match (a, b) {
        (ScalarValue::Float64(x), ScalarValue::Float64(y)) => {
            f64_to_minmax_u64(*x).cmp(&f64_to_minmax_u64(*y))
        }
        _ => cmp_scalars(a, b, &SortKey::asc(0), CmpMode::Sql3vl),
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
        let item = match val {
            Some(v) => (v, 1u64),
            None => (0.0, 0u64),
        };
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
pub(super) fn eval_op_on_partition(
    batch: &OwnedBatch,
    order: &[u32],
    peer_start: &[usize],
    bounds: &[(usize, usize)],
    op: &WindowOp,
    out_bufs: &mut Vec<BufferBacking<'static>>,
) -> Result<ColumnVector, EngineError> {
    let n = order.len();
    match op {
        WindowOp::RowNumber => {
            let vals: Vec<i64> = (1..=n as i64).collect();
            Ok(ColumnVector {
                logical_type: LogicalType::Int64,
                data: ColumnData::FlatI64(vals),
                validity: None,
            })
        }
        WindowOp::Rank => {
            let vals: Vec<i64> = peer_start.iter().map(|&ps| (ps + 1) as i64).collect();
            Ok(ColumnVector {
                logical_type: LogicalType::Int64,
                data: ColumnData::FlatI64(vals),
                validity: None,
            })
        }
        WindowOp::DenseRank => {
            let mut vals = Vec::with_capacity(n);
            let mut rank = 0i64;
            let mut last_ps = usize::MAX;
            for &ps in peer_start {
                if ps != last_ps {
                    rank += 1;
                    last_ps = ps;
                }
                vals.push(rank);
            }
            Ok(ColumnVector {
                logical_type: LogicalType::Int64,
                data: ColumnData::FlatI64(vals),
                validity: None,
            })
        }
        WindowOp::Lag {
            col,
            offset,
            default,
        } => eval_lag_lead_slice(
            &batch.columns[*col],
            &batch.buffers,
            Some(order),
            n,
            0,
            n,
            *offset,
            true,
            default.as_ref(),
            out_bufs,
        ),
        WindowOp::Lead {
            col,
            offset,
            default,
        } => eval_lag_lead_slice(
            &batch.columns[*col],
            &batch.buffers,
            Some(order),
            n,
            0,
            n,
            *offset,
            false,
            default.as_ref(),
            out_bufs,
        ),
        WindowOp::CountStar => {
            let mut vals = Vec::with_capacity(n);
            for &(lo, hi) in bounds {
                if lo > hi {
                    vals.push(0);
                } else {
                    vals.push((hi - lo + 1) as i64);
                }
            }
            Ok(ColumnVector {
                logical_type: LogicalType::Int64,
                data: ColumnData::FlatI64(vals),
                validity: None,
            })
        }
        WindowOp::Count(col_idx) => {
            let col = &batch.columns[*col_idx];
            let mut prefix = Vec::with_capacity(n + 1);
            prefix.push(0i64);
            let mut acc = 0i64;
            for &r in order {
                if !col_row_is_null(col, r as usize) {
                    acc += 1;
                }
                prefix.push(acc);
            }
            let mut vals = Vec::with_capacity(n);
            for &(lo, hi) in bounds {
                if lo > hi {
                    vals.push(0);
                } else {
                    vals.push(prefix[hi + 1] - prefix[lo]);
                }
            }
            Ok(ColumnVector {
                logical_type: LogicalType::Int64,
                data: ColumnData::FlatI64(vals),
                validity: None,
            })
        }
        WindowOp::Sum(col_idx) => eval_framed_sum(&batch.columns[*col_idx], order, bounds),
        WindowOp::Avg(col_idx) => eval_framed_avg(&batch.columns[*col_idx], order, bounds),
        WindowOp::Min(col_idx) => eval_framed_minmax(
            &batch.columns[*col_idx],
            &batch.buffers,
            order,
            bounds,
            false,
            out_bufs,
        ),
        WindowOp::Max(col_idx) => eval_framed_minmax(
            &batch.columns[*col_idx],
            &batch.buffers,
            order,
            bounds,
            true,
            out_bufs,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_lag_lead_slice(
    col: &ColumnVector,
    src_bufs: &[BufferBacking<'_>],
    full_order: Option<&[u32]>,
    n_total: usize,
    start: usize,
    end: usize,
    offset: usize,
    is_lag: bool,
    default: Option<&ScalarValue>,
    out_bufs: &mut Vec<BufferBacking<'static>>,
) -> Result<ColumnVector, EngineError> {
    let block_len = end - start;
    let ty = unwrap_dict_type(&col.logical_type);
    let coerced_default = match default {
        Some(def) => Some(coerce_lag_lead_default(&ty, def)?),
        None => None,
    };
    let mut dst = ColumnVector::new_empty(ty, block_len);
    let mut bm: Option<ValidityBitmap> = None;
    let mut str_arena = Vec::new();
    let buf_idx = out_bufs.len() as u32;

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
                    let b = bm.get_or_insert_with(|| ValidityBitmap::all_valid(block_len));
                    b.set_null(dst_r);
                    push_default_slot(&mut dst.data);
                } else {
                    copy_non_null_row_with_buf_idx(
                        col,
                        src_bufs,
                        phys,
                        &mut dst.data,
                        &mut str_arena,
                        buf_idx,
                    );
                }
            }
            None => match coerced_default.as_ref() {
                Some(def) if !def.is_null() => {
                    push_scalar_into_col_data_with_buf_idx(
                        def,
                        &mut dst.data,
                        &mut str_arena,
                        buf_idx,
                    );
                }
                _ => {
                    let b = bm.get_or_insert_with(|| ValidityBitmap::all_valid(block_len));
                    b.set_null(dst_r);
                    push_default_slot(&mut dst.data);
                }
            },
        }
    }

    if !str_arena.is_empty() {
        out_bufs.push(BufferBacking::from_vec(str_arena));
    }
    dst.validity = bm.filter(|b| !b.all_are_valid());
    Ok(dst)
}

/// Exact prefix-sum integer `SUM` or Two-Stack SWAG floating-point `SUM`.
fn eval_framed_sum(
    col: &ColumnVector,
    order: &[u32],
    bounds: &[(usize, usize)],
) -> Result<ColumnVector, EngineError> {
    let n = order.len();
    let out_ty = sum_output_type(&col.logical_type)?;

    if matches!(out_ty, LogicalType::Float64) {
        let mut out = Vec::with_capacity(n);
        let mut bm = ValidityBitmap::all_valid(n);
        let mut any_null = false;
        let mut swag = FloatSwag::new();
        let mut cur_lo = 0usize;
        let mut cur_hi = 0usize;

        for &(lo, hi) in bounds {
            if lo > hi {
                out.push(0.0);
                bm.set_null(out.len() - 1);
                any_null = true;
                continue;
            }
            if lo < cur_lo || hi + 1 < cur_hi {
                swag.clear();
                cur_lo = lo;
                cur_hi = lo;
            }
            while cur_hi <= hi {
                let r = order[cur_hi] as usize;
                let v = if col_row_is_null(col, r) {
                    None
                } else {
                    match &col.data {
                        ColumnData::FlatF64(vals) => Some(vals[r]),
                        _ => None,
                    }
                };
                swag.push_back(v);
                cur_hi += 1;
            }
            while cur_lo < lo {
                swag.pop_front();
                cur_lo += 1;
            }
            let (s, cnt) = swag.query();
            if cnt == 0 {
                bm.set_null(out.len());
                any_null = true;
                out.push(0.0);
            } else {
                out.push(s);
            }
        }

        return Ok(ColumnVector {
            logical_type: LogicalType::Float64,
            data: ColumnData::FlatF64(out),
            validity: any_null.then_some(bm),
        });
    }

    // Exact integer prefix sum (`O(1)` per row).
    let mut pref_sum = Vec::with_capacity(n + 1);
    let mut pref_cnt = Vec::with_capacity(n + 1);
    pref_sum.push(0i128);
    pref_cnt.push(0u64);
    let mut s = 0i128;
    let mut c = 0u64;
    for &r in order {
        let phys = r as usize;
        if !col_row_is_null(col, phys) {
            let v = match &col.data {
                ColumnData::FlatI32(vals) => i128::from(vals[phys]),
                ColumnData::FlatI64(vals) => i128::from(vals[phys]),
                ColumnData::FlatI128(vals) => vals[phys],
                _ => return Err(EngineError::TypeMismatch("SUM requires numeric column")),
            };
            s = s.wrapping_add(v);
            c += 1;
        }
        pref_sum.push(s);
        pref_cnt.push(c);
    }

    let mut out = Vec::with_capacity(n);
    let mut bm = ValidityBitmap::all_valid(n);
    let mut any_null = false;
    for (i, &(lo, hi)) in bounds.iter().enumerate() {
        if lo > hi {
            bm.set_null(i);
            any_null = true;
            out.push(0);
        } else {
            let cnt = pref_cnt[hi + 1] - pref_cnt[lo];
            if cnt == 0 {
                bm.set_null(i);
                any_null = true;
                out.push(0);
            } else {
                out.push(pref_sum[hi + 1].wrapping_sub(pref_sum[lo]));
            }
        }
    }

    Ok(ColumnVector {
        logical_type: out_ty,
        data: ColumnData::FlatI128(out),
        validity: any_null.then_some(bm),
    })
}

/// Exact integer prefix-sum `AVG` or Two-Stack SWAG floating-point `AVG`.
fn eval_framed_avg(
    col: &ColumnVector,
    order: &[u32],
    bounds: &[(usize, usize)],
) -> Result<ColumnVector, EngineError> {
    let n = order.len();
    match &col.data {
        ColumnData::FlatI32(_) | ColumnData::FlatI64(_) | ColumnData::FlatI128(_) => {
            let mut pref_sum = Vec::with_capacity(n + 1);
            let mut pref_cnt = Vec::with_capacity(n + 1);
            pref_sum.push(0i128);
            pref_cnt.push(0u64);
            let mut s = 0i128;
            let mut c = 0u64;
            for &r in order {
                let phys = r as usize;
                if !col_row_is_null(col, phys) {
                    let v = match &col.data {
                        ColumnData::FlatI32(vals) => i128::from(vals[phys]),
                        ColumnData::FlatI64(vals) => i128::from(vals[phys]),
                        ColumnData::FlatI128(vals) => vals[phys],
                        _ => unreachable!(),
                    };
                    s = s.wrapping_add(v);
                    c += 1;
                }
                pref_sum.push(s);
                pref_cnt.push(c);
            }

            let mut out = Vec::with_capacity(n);
            let mut bm = ValidityBitmap::all_valid(n);
            let mut any_null = false;
            for (i, &(lo, hi)) in bounds.iter().enumerate() {
                if lo > hi {
                    bm.set_null(i);
                    any_null = true;
                    out.push(0.0);
                } else {
                    let cnt = pref_cnt[hi + 1] - pref_cnt[lo];
                    if cnt == 0 {
                        bm.set_null(i);
                        any_null = true;
                        out.push(0.0);
                    } else {
                        let sum = pref_sum[hi + 1].wrapping_sub(pref_sum[lo]);
                        out.push(sum as f64 / cnt as f64);
                    }
                }
            }
            Ok(ColumnVector {
                logical_type: LogicalType::Float64,
                data: ColumnData::FlatF64(out),
                validity: any_null.then_some(bm),
            })
        }
        ColumnData::FlatF64(vals) => {
            let mut out = Vec::with_capacity(n);
            let mut bm = ValidityBitmap::all_valid(n);
            let mut any_null = false;
            let mut swag = FloatSwag::new();
            let mut cur_lo = 0usize;
            let mut cur_hi = 0usize;

            for &(lo, hi) in bounds {
                if lo > hi {
                    bm.set_null(out.len());
                    any_null = true;
                    out.push(0.0);
                    continue;
                }
                if lo < cur_lo || hi + 1 < cur_hi {
                    swag.clear();
                    cur_lo = lo;
                    cur_hi = lo;
                }
                while cur_hi <= hi {
                    let r = order[cur_hi] as usize;
                    let v = (!col_row_is_null(col, r)).then(|| vals[r]);
                    swag.push_back(v);
                    cur_hi += 1;
                }
                while cur_lo < lo {
                    swag.pop_front();
                    cur_lo += 1;
                }
                let (s, cnt) = swag.query();
                if cnt == 0 {
                    bm.set_null(out.len());
                    any_null = true;
                    out.push(0.0);
                } else {
                    out.push(s / cnt as f64);
                }
            }

            Ok(ColumnVector {
                logical_type: LogicalType::Float64,
                data: ColumnData::FlatF64(out),
                validity: any_null.then_some(bm),
            })
        }
        _ => Err(EngineError::TypeMismatch(
            "window AVG requires a numeric column",
        )),
    }
}

/// Monotonic deque `MIN`/`MAX` (`O(1)` amortized per row for monotonically sliding windows).
fn eval_framed_minmax(
    col: &ColumnVector,
    src_bufs: &[BufferBacking<'_>],
    order: &[u32],
    bounds: &[(usize, usize)],
    is_max: bool,
    out_bufs: &mut Vec<BufferBacking<'static>>,
) -> Result<ColumnVector, EngineError> {
    let n = order.len();
    let ty = unwrap_dict_type(&col.logical_type);
    let mut dst = ColumnVector::new_empty(ty, n);
    let mut bm = ValidityBitmap::all_valid(n);
    let mut any_null = false;
    let mut str_arena = Vec::new();
    let buf_idx = out_bufs.len() as u32;

    let mut deq: VecDeque<(usize, usize)> = VecDeque::new();
    let mut cur_hi = 0usize;
    let mut last_lo = 0usize;

    for (i, &(lo, hi)) in bounds.iter().enumerate() {
        if lo > hi {
            bm.set_null(i);
            any_null = true;
            push_default_slot(&mut dst.data);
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
                    let ord = cmp_window_val(col, src_bufs, phys, back_phys);
                    let dominates = if is_max {
                        ord != Ordering::Less
                    } else {
                        ord != Ordering::Greater
                    };
                    if dominates {
                        deq.pop_back();
                    } else {
                        break;
                    }
                }
                deq.push_back((cur_hi, phys));
            }
            cur_hi += 1;
        }

        while let Some(&(front_pos, _)) = deq.front() {
            if front_pos < lo {
                deq.pop_front();
            } else {
                break;
            }
        }

        if let Some(&(_, best_phys)) = deq.front() {
            copy_non_null_row_with_buf_idx(
                col,
                src_bufs,
                best_phys,
                &mut dst.data,
                &mut str_arena,
                buf_idx,
            );
        } else {
            bm.set_null(i);
            any_null = true;
            push_default_slot(&mut dst.data);
        }
    }

    if !str_arena.is_empty() {
        out_bufs.push(BufferBacking::from_vec(str_arena));
    }
    dst.validity = any_null.then_some(bm);
    Ok(dst)
}

#[inline]
pub(super) fn cmp_window_val(
    col: &ColumnVector,
    bufs: &[BufferBacking<'_>],
    a: usize,
    b: usize,
) -> Ordering {
    match &col.data {
        ColumnData::FlatI32(v) => v[a].cmp(&v[b]),
        ColumnData::FlatI64(v) => v[a].cmp(&v[b]),
        ColumnData::FlatI128(v) => v[a].cmp(&v[b]),
        ColumnData::FlatF64(v) => f64_to_minmax_u64(v[a]).cmp(&f64_to_minmax_u64(v[b])),
        ColumnData::FlatBool(v) => (v[a] != 0).cmp(&(v[b] != 0)),
        ColumnData::StringView(v) => v[a].cmp_with_buffers(&v[b], bufs, bufs),
        _ => Ordering::Equal,
    }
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
) -> ColumnVector {
    let out_len = local_end - local_start;
    let mut out = Vec::with_capacity(out_len);
    let mut swag = NonNullFloatSwag::with_capacity(prec.saturating_add(foll).min(4096) + 2);
    let mut cur_lo = 0usize;
    let mut cur_hi = 0usize;

    match order {
        None => {
            let slice = &vals[halo_start..halo_start + sub_len];
            for i in 0..local_end {
                let lo = i.saturating_sub(prec);
                let hi = i.saturating_add(foll).min(sub_len - 1);
                while cur_hi <= hi {
                    swag.push_back(slice[cur_hi]);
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
        }
        Some(ord) => {
            for i in 0..local_end {
                let lo = i.saturating_sub(prec);
                let hi = i.saturating_add(foll).min(sub_len - 1);
                while cur_hi <= hi {
                    swag.push_back(vals[ord[cur_hi] as usize]);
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
        }
    }

    ColumnVector {
        logical_type: LogicalType::Float64,
        data: ColumnData::FlatF64(out),
        validity: None,
    }
}

/// Fast direct bounded `ROWS BETWEEN prec PRECEDING AND foll FOLLOWING` `MIN`/`MAX` on non-null
/// `FlatF64`, using canonical `f64_to_sortable_u64` ordering in the monotonic deque so `NaN`
/// behaves identically to [`eval_framed_minmax`] and never masks finite values or fabricates `0.0`.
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
    is_max: bool,
) -> ColumnVector {
    let out_len = local_end - local_start;
    let mut out = Vec::with_capacity(out_len);
    let mut deq: VecDeque<(usize, u64, f64)> =
        VecDeque::with_capacity(prec.saturating_add(foll).min(4096) + 2);
    let mut cur_hi = 0usize;

    #[inline(always)]
    fn push_val(deq: &mut VecDeque<(usize, u64, f64)>, pos: usize, v: f64, is_max: bool) {
        let k = f64_to_minmax_u64(v);
        if is_max {
            while let Some(&(_, back_k, _)) = deq.back() {
                if k >= back_k {
                    deq.pop_back();
                } else {
                    break;
                }
            }
        } else {
            while let Some(&(_, back_k, _)) = deq.back() {
                if k <= back_k {
                    deq.pop_back();
                } else {
                    break;
                }
            }
        }
        deq.push_back((pos, k, v));
    }

    match order {
        None => {
            let slice = &vals[halo_start..halo_start + sub_len];
            for i in 0..local_end {
                let lo = i.saturating_sub(prec);
                let hi = i.saturating_add(foll).min(sub_len - 1);
                while cur_hi <= hi {
                    push_val(&mut deq, cur_hi, slice[cur_hi], is_max);
                    cur_hi += 1;
                }
                while let Some(&(front_pos, _, _)) = deq.front() {
                    if front_pos < lo {
                        deq.pop_front();
                    } else {
                        break;
                    }
                }
                if i >= local_start {
                    let &(_, _, best) = deq
                        .front()
                        .expect("non-empty bounded ROWS frame has at least one row");
                    out.push(best);
                }
            }
        }
        Some(ord) => {
            for i in 0..local_end {
                let lo = i.saturating_sub(prec);
                let hi = i.saturating_add(foll).min(sub_len - 1);
                while cur_hi <= hi {
                    push_val(&mut deq, cur_hi, vals[ord[cur_hi] as usize], is_max);
                    cur_hi += 1;
                }
                while let Some(&(front_pos, _, _)) = deq.front() {
                    if front_pos < lo {
                        deq.pop_front();
                    } else {
                        break;
                    }
                }
                if i >= local_start {
                    let &(_, _, best) = deq
                        .front()
                        .expect("non-empty bounded ROWS frame has at least one row");
                    out.push(best);
                }
            }
        }
    }

    ColumnVector {
        logical_type: LogicalType::Float64,
        data: ColumnData::FlatF64(out),
        validity: None,
    }
}
