//! Window peer-group detection, frame validation, and inclusive `[lo, hi]` frame bound
//! computation for `ROWS`, `RANGE` (numeric and temporal `INTERVAL`), and `GROUPS` frames,
//! plus `FrameExclude` subrange splitting.

use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::ir::{
    CmpMode, FrameBound, FrameExclude, FrameInterval, FrameKind, SortKey, WindowFrame,
};
use crate::model::columnar::{LogicalType, OwnedBatch, timestamp_to_nanos};

use super::super::eval_ops::{extract_col_f64, extract_col_i128};
use super::super::sort::{cmp_multi_keys, col_row_is_null};
use super::super::stdlib::{civil_from_days, days_from_civil_i64, days_in_month};
use super::super::{EngineError, unwrap_dict_type};

const NANOS_PER_DAY: i128 = 86_400_000_000_000;

/// Validates that frame offsets are non-negative and interval bounds are used only with `RANGE`.
pub(super) fn validate_frame(frame: WindowFrame) -> Result<(), EngineError> {
    let bad_num = |b| matches!(b, FrameBound::Preceding(k) | FrameBound::Following(k) if k < 0);
    if bad_num(frame.start) || bad_num(frame.end) {
        return Err(EngineError::InvalidPlan(
            "window frame offset must be non-negative",
        ));
    }
    let check_iv = |b: FrameBound| -> Result<(), EngineError> {
        if let FrameBound::PrecedingInterval(iv) | FrameBound::FollowingInterval(iv) = b {
            if frame.kind != FrameKind::Range {
                return Err(EngineError::InvalidPlan(
                    "INTERVAL frame bounds require RANGE frame kind",
                ));
            }
            if iv.is_negative() {
                return Err(EngineError::InvalidPlan(
                    "INTERVAL frame offset must be non-negative",
                ));
            }
        }
        Ok(())
    };
    check_iv(frame.start)?;
    check_iv(frame.end)?;
    Ok(())
}

/// Checks if a frame is a bounded `ROWS` frame `(prec, foll)` with `EXCLUDE NO OTHERS`.
#[inline]
pub(super) fn bounded_rows_offsets(frame: WindowFrame) -> Option<(usize, usize)> {
    if frame.exclude != FrameExclude::NoOthers {
        return None;
    }
    let to_usize = |k: i64| usize::try_from(k).unwrap_or(usize::MAX);
    match (frame.kind, frame.start, frame.end) {
        (FrameKind::Rows, FrameBound::Preceding(p), FrameBound::CurrentRow) if p >= 0 => {
            Some((to_usize(p), 0))
        }
        (FrameKind::Rows, FrameBound::Preceding(p), FrameBound::Following(f))
            if p >= 0 && f >= 0 =>
        {
            Some((to_usize(p), to_usize(f)))
        }
        (FrameKind::Rows, FrameBound::CurrentRow, FrameBound::CurrentRow) => Some((0, 0)),
        (FrameKind::Rows, FrameBound::CurrentRow, FrameBound::Following(f)) if f >= 0 => {
            Some((0, to_usize(f)))
        }
        _ => None,
    }
}

/// Splits an inclusive frame `[lo, hi]` for row `i` into `0..=3` disjoint inclusive subranges
/// after applying [`FrameExclude`].
#[inline]
pub(super) fn excluded_subranges(
    lo: usize,
    hi: usize,
    i: usize,
    peer_start: &[usize],
    peer_end: &[usize],
    exclude: FrameExclude,
) -> ([(usize, usize); 3], usize) {
    let mut out = [(1, 0); 3];
    if lo > hi {
        return (out, 0);
    }
    let mut len = 0usize;
    let mut push = |a: usize, b: usize| {
        if a <= b {
            out[len] = (a, b);
            len += 1;
        }
    };
    match exclude {
        FrameExclude::NoOthers => push(lo, hi),
        FrameExclude::CurrentRow => {
            if i < lo || i > hi {
                push(lo, hi);
            } else {
                if i > lo {
                    push(lo, i - 1);
                }
                if i < hi {
                    push(i + 1, hi);
                }
            }
        }
        FrameExclude::Group | FrameExclude::Ties => {
            let (ps, pe) = (peer_start[i], peer_end[i]);
            if pe < lo || ps > hi {
                push(lo, hi);
            } else {
                if ps > lo {
                    push(lo, ps - 1);
                }
                if matches!(exclude, FrameExclude::Ties) && i >= lo && i <= hi {
                    push(i, i);
                }
                if pe < hi {
                    push(pe + 1, hi);
                }
            }
        }
    }
    (out, len)
}

/// Computes peer-group boundaries (`peer_start[i]`, `peer_end[i]` inclusive) for sorted partition
/// indices `order`.
pub(super) fn compute_peer_bounds(
    batch: &OwnedBatch,
    order: &[u32],
    order_by: &[SortKey],
    cmp_mode: CmpMode,
) -> (Vec<usize>, Vec<usize>) {
    let n = order.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    if order_by.is_empty() {
        return (vec![0; n], vec![n - 1; n]);
    }
    let (mut peer_start, mut peer_end, mut i) = (vec![0usize; n], vec![0usize; n], 0);
    while i < n {
        let mut j = i + 1;
        while j < n
            && cmp_multi_keys(
                batch,
                order[i] as usize,
                order[j] as usize,
                order_by,
                cmp_mode,
            ) == Ordering::Equal
        {
            j += 1;
        }
        for p in i..j {
            peer_start[p] = i;
            peer_end[p] = j - 1;
        }
        i = j;
    }
    (peer_start, peer_end)
}

/// Shifts a Unix-epoch day count by signed calendar `months` (clamping day-of-month to the
/// target month's last day) plus signed `days`.
#[inline]
fn shift_calendar_days(epoch_days: i64, months: i64, days: i64) -> i64 {
    let shifted_days = if months != 0 {
        let (y, m, d) =
            civil_from_days(epoch_days.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32);
        let total_m = y
            .saturating_mul(12)
            .saturating_add(i64::from(m) - 1)
            .saturating_add(months);
        let new_y = total_m.div_euclid(12);
        let new_m = (total_m.rem_euclid(12) + 1) as u32;
        let clamped_d = d.min(days_in_month(new_y, new_m));
        days_from_civil_i64(new_y, i64::from(new_m), i64::from(clamped_d))
    } else {
        epoch_days
    };
    shifted_days.saturating_add(days)
}

/// Shifts a nanosecond-since-epoch timestamp by [`FrameInterval`] (`add == true` adds, `false`
/// subtracts).
#[inline]
fn shift_nanos_by_interval(ts_nanos: i128, iv: FrameInterval, add: bool) -> i128 {
    let sign = if add { 1i64 } else { -1i64 };
    let months = i64::from(iv.months) * sign;
    let days = i64::from(iv.days) * sign;
    let nanos = i128::from(iv.nanos) * i128::from(sign);
    if months == 0 {
        return ts_nanos
            .saturating_add(i128::from(days).saturating_mul(NANOS_PER_DAY))
            .saturating_add(nanos);
    }
    let base_days = ts_nanos.div_euclid(NANOS_PER_DAY) as i64;
    let rem_nanos = ts_nanos.rem_euclid(NANOS_PER_DAY);
    let new_days = shift_calendar_days(base_days, months, days);
    i128::from(new_days)
        .saturating_mul(NANOS_PER_DAY)
        .saturating_add(rem_nanos)
        .saturating_add(nanos)
}

#[inline]
fn scaled_range_delta(k: i64, scale: i8, round_up: bool) -> i128 {
    let k128 = i128::from(k);
    if scale == 0 || k128 == 0 {
        return k128;
    }
    if scale > 0 {
        k128.saturating_mul(10i128.saturating_pow(scale as u32))
    } else {
        let pow = 10i128.saturating_pow((-i32::from(scale)) as u32);
        if pow == i128::MAX {
            i128::from(round_up)
        } else if round_up {
            (k128 / pow) + i128::from((k128 % pow) != 0)
        } else {
            k128 / pow
        }
    }
}

#[inline]
fn peer_bound_range(
    frame: WindowFrame,
    i: usize,
    n: usize,
    peer_start: &[usize],
    peer_end: &[usize],
) -> (usize, usize) {
    let lo = match frame.start {
        FrameBound::UnboundedPreceding => 0,
        FrameBound::UnboundedFollowing => peer_start[n - 1],
        _ => peer_start[i],
    };
    let hi = match frame.end {
        FrameBound::UnboundedPreceding => peer_end[0],
        FrameBound::UnboundedFollowing => n - 1,
        _ => peer_end[i],
    };
    if lo > hi { (1, 0) } else { (lo, hi) }
}

/// Shared `RANGE` bound scan for ordered numeric or temporal slices (`None` represents NULL or
/// NaN peer blocks outside the finite continuum). Uses linear two-pointer advancement for
/// monotonic shifts and binary search over the contiguous non-null slice when calendar-month
/// day clamping makes `Timestamp64` bound shifts non-monotonic.
#[allow(clippy::too_many_arguments)]
fn compute_range_bounds_ordered<T: Copy + PartialOrd>(
    vals: &[Option<T>],
    desc: bool,
    use_bsearch: bool,
    frame: WindowFrame,
    peer_start: &[usize],
    peer_end: &[usize],
    shift_num: impl Fn(T, i64, bool, bool) -> T,
    shift_iv: impl Fn(T, FrameInterval, bool) -> T,
) -> Vec<(usize, usize)> {
    let n = vals.len();
    let mut bounds = Vec::with_capacity(n);
    let (mut lo_ptr, mut hi_ptr) = (0usize, 0usize);
    let nn_start = vals.iter().position(Option::is_some).unwrap_or(n);
    let nn_end = vals
        .iter()
        .rposition(Option::is_some)
        .map_or(nn_start, |p| p + 1);
    let nn_slice = &vals[nn_start..nn_end];

    let cmp_target = |v: T, target: T, inclusive: bool| match (desc, inclusive) {
        (false, false) => v < target,
        (false, true) => v <= target,
        (true, false) => v > target,
        (true, true) => v >= target,
    };

    let resolve_ptr = |ptr: &mut usize, i: usize, target: T, inclusive: bool| -> usize {
        if use_bsearch {
            nn_start
                + nn_slice.partition_point(|x| x.is_some_and(|v| cmp_target(v, target, inclusive)))
        } else {
            while *ptr < n && vals[*ptr].map_or(*ptr < i, |v| cmp_target(v, target, inclusive)) {
                *ptr += 1;
            }
            *ptr
        }
    };

    let shift_bound = |cur: T, b: FrameBound, is_end: bool| match b {
        FrameBound::Preceding(k) => shift_num(cur, k, desc, is_end),
        FrameBound::Following(k) => shift_num(cur, k, !desc, !is_end),
        FrameBound::PrecedingInterval(iv) => shift_iv(cur, iv, desc),
        FrameBound::FollowingInterval(iv) => shift_iv(cur, iv, !desc),
        _ => unreachable!(),
    };

    for i in 0..n {
        let Some(cur) = vals[i] else {
            bounds.push(peer_bound_range(frame, i, n, peer_start, peer_end));
            continue;
        };

        let lo = match frame.start {
            FrameBound::UnboundedPreceding => 0,
            FrameBound::UnboundedFollowing => peer_start[n - 1],
            FrameBound::CurrentRow => peer_start[i],
            b => resolve_ptr(&mut lo_ptr, i, shift_bound(cur, b, false), false),
        };
        let hi_opt = match frame.end {
            FrameBound::UnboundedFollowing => Some(n - 1),
            FrameBound::UnboundedPreceding => Some(peer_end[0]),
            FrameBound::CurrentRow => Some(peer_end[i]),
            b => resolve_ptr(&mut hi_ptr, i, shift_bound(cur, b, true), true).checked_sub(1),
        };
        bounds.push(match hi_opt {
            Some(hi) if lo <= hi && hi < n => (lo, hi),
            _ => (1, 0),
        });
    }
    bounds
}

/// Computes inclusive `[lo, hi]` window frame bounds for every row `i` in `0..order.len()`.
/// Returns `(lo, hi)` where `lo > hi` indicates an empty frame (represented as `(1, 0)`).
pub(super) fn compute_frame_bounds(
    batch: &OwnedBatch,
    order: &[u32],
    order_by: &[SortKey],
    frame: WindowFrame,
    peer_start: &[usize],
    peer_end: &[usize],
) -> Result<Vec<(usize, usize)>, EngineError> {
    validate_frame(frame)?;
    let n = order.len();
    if n == 0 {
        return Ok(Vec::new());
    }

    let clamp_idx_bounds = |cur: usize, count: usize| -> Option<(usize, usize)> {
        let (cur, max_idx) = (cur as i128, count as i128 - 1);
        let resolve = |b: FrameBound| match b {
            FrameBound::UnboundedPreceding => 0,
            FrameBound::Preceding(k) => cur.saturating_sub(i128::from(k)),
            FrameBound::CurrentRow => cur,
            FrameBound::Following(k) => cur.saturating_add(i128::from(k)),
            FrameBound::UnboundedFollowing => max_idx,
            FrameBound::PrecedingInterval(_) | FrameBound::FollowingInterval(_) => {
                unreachable!("validated above")
            }
        };
        let (lo, hi) = (resolve(frame.start), resolve(frame.end));
        (hi >= 0 && lo <= max_idx && lo <= hi)
            .then(|| (lo.max(0) as usize, hi.min(max_idx) as usize))
    };

    match frame.kind {
        FrameKind::Rows => Ok((0..n)
            .map(|i| clamp_idx_bounds(i, n).unwrap_or((1, 0)))
            .collect()),
        FrameKind::Groups => {
            let (mut g_starts, mut g_ends, mut row_to_g, mut idx) =
                (Vec::new(), Vec::new(), vec![0usize; n], 0usize);
            while idx < n {
                let (g, end) = (g_starts.len(), peer_end[idx]);
                g_starts.push(idx);
                g_ends.push(end);
                row_to_g[idx..=end].fill(g);
                idx = end + 1;
            }
            let ng = g_starts.len();
            Ok((0..n)
                .map(|i| {
                    clamp_idx_bounds(row_to_g[i], ng)
                        .map_or((1, 0), |(lo, hi)| (g_starts[lo], g_ends[hi]))
                })
                .collect())
        }
        FrameKind::Range => {
            let has_iv = |b| {
                matches!(
                    b,
                    FrameBound::PrecedingInterval(_) | FrameBound::FollowingInterval(_)
                )
            };
            let has_nz_num =
                |b| matches!(b, FrameBound::Preceding(k) | FrameBound::Following(k) if k != 0);
            let needs_iv = has_iv(frame.start) || has_iv(frame.end);
            if !needs_iv && !has_nz_num(frame.start) && !has_nz_num(frame.end) {
                return Ok((0..n)
                    .map(|i| peer_bound_range(frame, i, n, peer_start, peer_end))
                    .collect());
            }

            if order_by.len() != 1 {
                return Err(EngineError::InvalidPlan(
                    "RANGE frame with offset requires exactly one ORDER BY column",
                ));
            }
            let key = order_by[0];
            let col = &batch.columns[key.col];
            let ty = unwrap_dict_type(&col.logical_type);

            if needs_iv
                || matches!(
                    ty,
                    LogicalType::Int32
                        | LogicalType::Int64
                        | LogicalType::Date32
                        | LogicalType::Timestamp64 { .. }
                        | LogicalType::Decimal { .. }
                )
            {
                let ts_unit = match ty {
                    LogicalType::Date32 => None,
                    LogicalType::Timestamp64 { unit, .. } => Some(unit),
                    _ if needs_iv => {
                        return Err(EngineError::InvalidPlan(
                            "INTERVAL RANGE frame requires Date32 or Timestamp64 ORDER BY column",
                        ));
                    }
                    _ => None,
                };
                let scale = match ty {
                    LogicalType::Decimal { scale, .. } => scale,
                    _ => 0,
                };
                let has_months = |b| {
                    matches!(
                        b,
                        FrameBound::PrecedingInterval(iv) | FrameBound::FollowingInterval(iv)
                            if iv.months != 0
                    )
                };
                let use_bsearch = needs_iv
                    && ts_unit.is_some()
                    && (has_months(frame.start) || has_months(frame.end));
                let vals: Vec<Option<i128>> = order
                    .iter()
                    .map(|&r| {
                        (!col_row_is_null(col, r as usize))
                            .then(|| extract_col_i128(col, r as usize))
                            .flatten()
                            .map(|v| {
                                if !needs_iv {
                                    v
                                } else if let Some(u) = ts_unit {
                                    timestamp_to_nanos(v as i64, u)
                                } else {
                                    v.saturating_mul(NANOS_PER_DAY)
                                }
                            })
                    })
                    .collect();
                return Ok(compute_range_bounds_ordered(
                    &vals,
                    key.descending,
                    use_bsearch,
                    frame,
                    peer_start,
                    peer_end,
                    |cur, k, add, round_up| {
                        let d = if needs_iv {
                            match ts_unit {
                                Some(u) => timestamp_to_nanos(k, u),
                                None => i128::from(k).saturating_mul(NANOS_PER_DAY),
                            }
                        } else {
                            scaled_range_delta(k, scale, round_up)
                        };
                        if add {
                            cur.saturating_add(d)
                        } else {
                            cur.saturating_sub(d)
                        }
                    },
                    shift_nanos_by_interval,
                ));
            }
            if ty == LogicalType::Float64 {
                let vals: Vec<Option<f64>> = order
                    .iter()
                    .map(|&r| {
                        (!col_row_is_null(col, r as usize))
                            .then(|| extract_col_f64(col, r as usize))
                            .flatten()
                            .filter(|v| !v.is_nan())
                    })
                    .collect();
                return Ok(compute_range_bounds_ordered(
                    &vals,
                    key.descending,
                    false,
                    frame,
                    peer_start,
                    peer_end,
                    |cur, k, add, _| if add { cur + k as f64 } else { cur - k as f64 },
                    |cur, _, _| cur,
                ));
            }
            Err(EngineError::InvalidPlan(
                "RANGE frame with numeric offset requires a numeric ORDER BY column",
            ))
        }
    }
}
