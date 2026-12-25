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
        FrameExclude::Group => {
            let (ps, pe) = (peer_start[i], peer_end[i]);
            if pe < lo || ps > hi {
                push(lo, hi);
            } else {
                if ps > lo {
                    push(lo, ps - 1);
                }
                if pe < hi {
                    push(pe + 1, hi);
                }
            }
        }
        FrameExclude::Ties => {
            let (ps, pe) = (peer_start[i], peer_end[i]);
            if pe < lo || ps > hi {
                push(lo, hi);
            } else {
                if ps > lo {
                    push(lo, ps - 1);
                }
                if i >= lo && i <= hi {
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

/// Hinnant civil-date algorithm: days since 1970-01-01 -> `(year, month 1..=12, day 1..=31)`.
#[inline]
const fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (y + if m <= 2 { 1 } else { 0 }, m as u32, d as u32)
}

/// Hinnant civil-date algorithm: `(year, month 1..=12, day 1..=31)` -> days since 1970-01-01.
#[inline]
const fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = y - if m <= 2 { 1 } else { 0 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let m64 = m as u64;
    let doy = (153 * (if m64 > 2 { m64 - 3 } else { m64 + 9 }) + 2) / 5 + (d as u64) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + (doe as i64) - 719_468
}

#[inline]
const fn days_in_month(y: i64, m: u32) -> u32 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0) {
                29
            } else {
                28
            }
        }
        _ => 30,
    }
}

/// Shifts a Unix-epoch day count by signed calendar `months` (clamping day-of-month to the
/// target month's last day) plus signed `days`.
#[inline]
fn shift_calendar_days(epoch_days: i64, months: i64, days: i64) -> i64 {
    let shifted_days = if months != 0 {
        let (y, m, d) = civil_from_days(epoch_days);
        let total_m = y
            .saturating_mul(12)
            .saturating_add(i64::from(m) - 1)
            .saturating_add(months);
        let new_y = total_m.div_euclid(12);
        let new_m = (total_m.rem_euclid(12) + 1) as u32;
        let clamped_d = d.min(days_in_month(new_y, new_m));
        days_from_civil(new_y, new_m, clamped_d)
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

    let resolve_ptr = |ptr: &mut usize, i: usize, target: T, inclusive: bool| -> usize {
        if use_bsearch {
            nn_start
                + nn_slice.partition_point(|x| match *x {
                    Some(v) => match (desc, inclusive) {
                        (false, false) => v < target,
                        (false, true) => v <= target,
                        (true, false) => v > target,
                        (true, true) => v >= target,
                    },
                    None => false,
                })
        } else {
            while *ptr < n {
                let step = match vals[*ptr] {
                    Some(v) => match (desc, inclusive) {
                        (false, false) => v < target,
                        (false, true) => v <= target,
                        (true, false) => v > target,
                        (true, true) => v >= target,
                    },
                    None => *ptr < i,
                };
                if step {
                    *ptr += 1;
                } else {
                    break;
                }
            }
            *ptr
        }
    };

    for i in 0..n {
        let Some(cur) = vals[i] else {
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
            bounds.push(if lo > hi { (1, 0) } else { (lo, hi) });
            continue;
        };

        let lo = match frame.start {
            FrameBound::UnboundedPreceding => 0,
            FrameBound::UnboundedFollowing => peer_start[n - 1],
            FrameBound::CurrentRow => peer_start[i],
            FrameBound::Preceding(k) => {
                resolve_ptr(&mut lo_ptr, i, shift_num(cur, k, desc, false), false)
            }
            FrameBound::Following(k) => {
                resolve_ptr(&mut lo_ptr, i, shift_num(cur, k, !desc, true), false)
            }
            FrameBound::PrecedingInterval(iv) => {
                resolve_ptr(&mut lo_ptr, i, shift_iv(cur, iv, desc), false)
            }
            FrameBound::FollowingInterval(iv) => {
                resolve_ptr(&mut lo_ptr, i, shift_iv(cur, iv, !desc), false)
            }
        };

        let hi_opt = match frame.end {
            FrameBound::UnboundedFollowing => Some(n - 1),
            FrameBound::UnboundedPreceding => Some(peer_end[0]),
            FrameBound::CurrentRow => Some(peer_end[i]),
            FrameBound::Preceding(k) => {
                resolve_ptr(&mut hi_ptr, i, shift_num(cur, k, desc, true), true).checked_sub(1)
            }
            FrameBound::Following(k) => {
                resolve_ptr(&mut hi_ptr, i, shift_num(cur, k, !desc, false), true).checked_sub(1)
            }
            FrameBound::PrecedingInterval(iv) => {
                resolve_ptr(&mut hi_ptr, i, shift_iv(cur, iv, desc), true).checked_sub(1)
            }
            FrameBound::FollowingInterval(iv) => {
                resolve_ptr(&mut hi_ptr, i, shift_iv(cur, iv, !desc), true).checked_sub(1)
            }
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

    match frame.kind {
        FrameKind::Rows => {
            let n_i128 = n as i128;
            let resolve = |ii: i128, b: FrameBound| match b {
                FrameBound::UnboundedPreceding => 0,
                FrameBound::Preceding(k) => ii.saturating_sub(i128::from(k)),
                FrameBound::CurrentRow => ii,
                FrameBound::Following(k) => ii.saturating_add(i128::from(k)),
                FrameBound::UnboundedFollowing => n_i128 - 1,
                FrameBound::PrecedingInterval(_) | FrameBound::FollowingInterval(_) => {
                    unreachable!("validated above")
                }
            };
            Ok((0..n)
                .map(|i| {
                    let (lo_raw, hi_raw) = (
                        resolve(i as i128, frame.start),
                        resolve(i as i128, frame.end),
                    );
                    if hi_raw < 0 || lo_raw >= n_i128 || lo_raw > hi_raw {
                        (1, 0)
                    } else {
                        (lo_raw.max(0) as usize, hi_raw.min(n_i128 - 1) as usize)
                    }
                })
                .collect())
        }
        FrameKind::Groups => {
            let mut g_starts = Vec::new();
            let mut g_ends = Vec::new();
            let mut row_to_g = vec![0usize; n];
            let mut idx = 0usize;
            while idx < n {
                let g = g_starts.len();
                let end = peer_end[idx];
                g_starts.push(idx);
                g_ends.push(end);
                row_to_g[idx..=end].fill(g);
                idx = end + 1;
            }
            let ng = g_starts.len() as i128;
            let to_idx = |v: i128| v.clamp(0, ng - 1) as usize;
            Ok((0..n)
                .map(|i| {
                    let g = row_to_g[i] as i128;
                    let lo_g = match frame.start {
                        FrameBound::UnboundedPreceding => 0,
                        FrameBound::Preceding(k) => g.saturating_sub(i128::from(k)),
                        FrameBound::CurrentRow => g,
                        FrameBound::Following(k) => g.saturating_add(i128::from(k)),
                        FrameBound::UnboundedFollowing => ng - 1,
                        _ => unreachable!(),
                    };
                    let hi_g = match frame.end {
                        FrameBound::UnboundedPreceding => 0,
                        FrameBound::Preceding(k) => g.saturating_sub(i128::from(k)),
                        FrameBound::CurrentRow => g,
                        FrameBound::Following(k) => g.saturating_add(i128::from(k)),
                        FrameBound::UnboundedFollowing => ng - 1,
                        _ => unreachable!(),
                    };
                    if hi_g < 0 || lo_g >= ng || lo_g > hi_g {
                        (1, 0)
                    } else {
                        (g_starts[to_idx(lo_g)], g_ends[to_idx(hi_g)])
                    }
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
                    .map(|i| {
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
                    })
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

            if needs_iv {
                match ty {
                    LogicalType::Date32 => {
                        let vals: Vec<Option<i128>> = order
                            .iter()
                            .map(|&r| {
                                (!col_row_is_null(col, r as usize))
                                    .then(|| extract_col_i128(col, r as usize))
                                    .flatten()
                                    .map(|d| d.saturating_mul(NANOS_PER_DAY))
                            })
                            .collect();
                        return Ok(compute_range_bounds_ordered(
                            &vals,
                            key.descending,
                            false,
                            frame,
                            peer_start,
                            peer_end,
                            |cur, k, add, _| {
                                let d = i128::from(k).saturating_mul(NANOS_PER_DAY);
                                if add {
                                    cur.saturating_add(d)
                                } else {
                                    cur.saturating_sub(d)
                                }
                            },
                            shift_nanos_by_interval,
                        ));
                    }
                    LogicalType::Timestamp64 { unit, .. } => {
                        let has_months = |b| {
                            matches!(
                                b,
                                FrameBound::PrecedingInterval(iv)
                                    | FrameBound::FollowingInterval(iv)
                                    if iv.months != 0
                            )
                        };
                        let use_bsearch = has_months(frame.start) || has_months(frame.end);
                        let vals: Vec<Option<i128>> = order
                            .iter()
                            .map(|&r| {
                                (!col_row_is_null(col, r as usize))
                                    .then(|| extract_col_i128(col, r as usize))
                                    .flatten()
                                    .map(|t| timestamp_to_nanos(t as i64, unit))
                            })
                            .collect();
                        return Ok(compute_range_bounds_ordered(
                            &vals,
                            key.descending,
                            use_bsearch,
                            frame,
                            peer_start,
                            peer_end,
                            |cur, k, add, _| {
                                let d = timestamp_to_nanos(k, unit);
                                if add {
                                    cur.saturating_add(d)
                                } else {
                                    cur.saturating_sub(d)
                                }
                            },
                            shift_nanos_by_interval,
                        ));
                    }
                    _ => {
                        return Err(EngineError::InvalidPlan(
                            "INTERVAL RANGE frame requires Date32 or Timestamp64 ORDER BY column",
                        ));
                    }
                }
            }

            match ty {
                LogicalType::Int32
                | LogicalType::Int64
                | LogicalType::Date32
                | LogicalType::Timestamp64 { .. }
                | LogicalType::Decimal { .. } => {
                    let scale = match ty {
                        LogicalType::Decimal { scale, .. } => scale,
                        _ => 0,
                    };
                    let vals: Vec<Option<i128>> = order
                        .iter()
                        .map(|&r| {
                            (!col_row_is_null(col, r as usize))
                                .then(|| extract_col_i128(col, r as usize))
                                .flatten()
                        })
                        .collect();
                    Ok(compute_range_bounds_ordered(
                        &vals,
                        key.descending,
                        false,
                        frame,
                        peer_start,
                        peer_end,
                        |cur, k, add, round_up| {
                            let d = scaled_range_delta(k, scale, round_up);
                            if add {
                                cur.saturating_add(d)
                            } else {
                                cur.saturating_sub(d)
                            }
                        },
                        |cur, _, _| cur,
                    ))
                }
                LogicalType::Float64 => {
                    let vals: Vec<Option<f64>> = order
                        .iter()
                        .map(|&r| {
                            (!col_row_is_null(col, r as usize))
                                .then(|| extract_col_f64(col, r as usize))
                                .flatten()
                                .filter(|v| !v.is_nan())
                        })
                        .collect();
                    Ok(compute_range_bounds_ordered(
                        &vals,
                        key.descending,
                        false,
                        frame,
                        peer_start,
                        peer_end,
                        |cur, k, add, _| if add { cur + k as f64 } else { cur - k as f64 },
                        |cur, _, _| cur,
                    ))
                }
                _ => Err(EngineError::InvalidPlan(
                    "RANGE frame with numeric offset requires a numeric ORDER BY column",
                )),
            }
        }
    }
}
