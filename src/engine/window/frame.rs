//! Window peer-group detection, frame validation, and inclusive `[lo, hi]` frame bound
//! computation for `ROWS` and `RANGE` frames.

use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::ir::{CmpMode, FrameBound, FrameKind, SortKey, WindowFrame};
use crate::model::columnar::{LogicalType, OwnedBatch};

use super::super::eval_ops::{extract_col_f64, extract_col_i128};
use super::super::sort::{cmp_multi_keys, col_row_is_null};
use super::super::{EngineError, unwrap_dict_type};

/// Validates that numeric frame offsets are non-negative.
pub(super) fn validate_frame(frame: WindowFrame) -> Result<(), EngineError> {
    let bad = |b| matches!(b, FrameBound::Preceding(k) | FrameBound::Following(k) if k < 0);
    if bad(frame.start) || bad(frame.end) {
        return Err(EngineError::InvalidPlan(
            "window frame offset must be non-negative",
        ));
    }
    Ok(())
}

/// Checks if a frame is a bounded `ROWS` frame `(prec, foll)` with `prec >= 0 && foll >= 0`,
/// saturating large `i64` offsets safely to `usize::MAX` on 32-bit targets.
#[inline]
pub(super) fn bounded_rows_offsets(frame: WindowFrame) -> Option<(usize, usize)> {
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

/// Shared two-pointer `RANGE` bound scan for ordered numeric slices (`None` represents NULL or NaN
/// peer blocks outside the finite numeric continuum).
fn compute_range_bounds_ordered<T: Copy + PartialOrd>(
    vals: &[Option<T>],
    desc: bool,
    frame: WindowFrame,
    peer_start: &[usize],
    peer_end: &[usize],
    shift: impl Fn(T, i64, bool, bool) -> T,
) -> Vec<(usize, usize)> {
    let n = vals.len();
    let mut bounds = Vec::with_capacity(n);
    let (mut lo_ptr, mut hi_ptr) = (0usize, 0usize);

    let advance_ptr = |ptr: &mut usize, i: usize, target: T, inclusive: bool| {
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
                advance_ptr(&mut lo_ptr, i, shift(cur, k, desc, false), false);
                lo_ptr
            }
            FrameBound::Following(k) => {
                advance_ptr(&mut lo_ptr, i, shift(cur, k, !desc, true), false);
                lo_ptr
            }
        };

        let hi_opt = match frame.end {
            FrameBound::UnboundedFollowing => Some(n - 1),
            FrameBound::UnboundedPreceding => Some(peer_end[0]),
            FrameBound::CurrentRow => Some(peer_end[i]),
            FrameBound::Preceding(k) => {
                advance_ptr(&mut hi_ptr, i, shift(cur, k, desc, true), true);
                hi_ptr.checked_sub(1)
            }
            FrameBound::Following(k) => {
                advance_ptr(&mut hi_ptr, i, shift(cur, k, !desc, false), true);
                hi_ptr.checked_sub(1)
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
        FrameKind::Range => {
            let has_nz =
                |b| matches!(b, FrameBound::Preceding(k) | FrameBound::Following(k) if k != 0);
            if !has_nz(frame.start) && !has_nz(frame.end) {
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
                    "RANGE frame with numeric offset requires exactly one ORDER BY column",
                ));
            }
            let key = order_by[0];
            let col = &batch.columns[key.col];
            match unwrap_dict_type(&col.logical_type) {
                LogicalType::Int32
                | LogicalType::Int64
                | LogicalType::Date32
                | LogicalType::Timestamp64 { .. }
                | LogicalType::Decimal { .. } => {
                    let scale = match unwrap_dict_type(&col.logical_type) {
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
                        frame,
                        peer_start,
                        peer_end,
                        |cur, k, add, _| if add { cur + k as f64 } else { cur - k as f64 },
                    ))
                }
                _ => Err(EngineError::InvalidPlan(
                    "RANGE frame with numeric offset requires a numeric ORDER BY column",
                )),
            }
        }
    }
}
