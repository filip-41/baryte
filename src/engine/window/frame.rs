//! Window peer-group detection, frame validation, and inclusive `[lo, hi]` frame bound
//! computation for `ROWS` and `RANGE` frames.

use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::ir::{CmpMode, FrameBound, FrameKind, SortKey, WindowFrame};
use crate::model::columnar::{ColumnData, ColumnVector, OwnedBatch};

use super::super::EngineError;
use super::super::sort::{cmp_multi_keys, col_row_is_null};

/// Validates that numeric frame offsets are non-negative.
pub(super) fn validate_frame(frame: WindowFrame) -> Result<(), EngineError> {
    let bad =
        |b: FrameBound| matches!(b, FrameBound::Preceding(k) | FrameBound::Following(k) if k < 0);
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
            Some((to_usize(p), 0usize))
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
    let mut peer_start = vec![0usize; n];
    let mut peer_end = vec![0usize; n];
    let mut i = 0;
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
fn order_val_as_i128(col: &ColumnVector, row: usize) -> Option<i128> {
    if col_row_is_null(col, row) {
        return None;
    }
    match &col.data {
        ColumnData::FlatI32(v) => Some(i128::from(v[row])),
        ColumnData::FlatI64(v) => Some(i128::from(v[row])),
        ColumnData::FlatI128(v) => Some(v[row]),
        _ => None,
    }
}

#[inline]
fn order_val_as_f64(col: &ColumnVector, row: usize) -> Option<f64> {
    if col_row_is_null(col, row) {
        return None;
    }
    match &col.data {
        ColumnData::FlatF64(v) => Some(v[row]),
        _ => None,
    }
}

fn compute_range_bounds_i128(
    vals: &[Option<i128>],
    desc: bool,
    frame: WindowFrame,
    peer_start: &[usize],
    peer_end: &[usize],
) -> Vec<(usize, usize)> {
    let n = vals.len();
    let mut bounds = Vec::with_capacity(n);
    let mut lo_ptr = 0usize;
    let mut hi_ptr = 0usize;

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
            FrameBound::UnboundedFollowing => n - 1,
            FrameBound::CurrentRow => peer_start[i],
            FrameBound::Preceding(k) => {
                let target = if desc {
                    cur.saturating_add(i128::from(k))
                } else {
                    cur.saturating_sub(i128::from(k))
                };
                while lo_ptr < n {
                    match vals[lo_ptr] {
                        Some(v) => {
                            let before = if desc { v > target } else { v < target };
                            if before {
                                lo_ptr += 1;
                            } else {
                                break;
                            }
                        }
                        None => {
                            if lo_ptr < i {
                                lo_ptr += 1;
                            } else {
                                break;
                            }
                        }
                    }
                }
                lo_ptr
            }
            FrameBound::Following(k) => {
                let target = if desc {
                    cur.saturating_sub(i128::from(k))
                } else {
                    cur.saturating_add(i128::from(k))
                };
                while lo_ptr < n {
                    match vals[lo_ptr] {
                        Some(v) => {
                            let before = if desc { v > target } else { v < target };
                            if before {
                                lo_ptr += 1;
                            } else {
                                break;
                            }
                        }
                        None => {
                            if lo_ptr < i {
                                lo_ptr += 1;
                            } else {
                                break;
                            }
                        }
                    }
                }
                lo_ptr
            }
        };

        let hi_opt: Option<usize> = match frame.end {
            FrameBound::UnboundedFollowing => Some(n - 1),
            FrameBound::UnboundedPreceding => Some(0),
            FrameBound::CurrentRow => Some(peer_end[i]),
            FrameBound::Preceding(k) => {
                let target = if desc {
                    cur.saturating_add(i128::from(k))
                } else {
                    cur.saturating_sub(i128::from(k))
                };
                while hi_ptr < n {
                    match vals[hi_ptr] {
                        Some(v) => {
                            let within = if desc { v >= target } else { v <= target };
                            if within {
                                hi_ptr += 1;
                            } else {
                                break;
                            }
                        }
                        None => {
                            if hi_ptr < i {
                                hi_ptr += 1;
                            } else {
                                break;
                            }
                        }
                    }
                }
                hi_ptr.checked_sub(1)
            }
            FrameBound::Following(k) => {
                let target = if desc {
                    cur.saturating_sub(i128::from(k))
                } else {
                    cur.saturating_add(i128::from(k))
                };
                while hi_ptr < n {
                    match vals[hi_ptr] {
                        Some(v) => {
                            let within = if desc { v >= target } else { v <= target };
                            if within {
                                hi_ptr += 1;
                            } else {
                                break;
                            }
                        }
                        None => {
                            if hi_ptr < i {
                                hi_ptr += 1;
                            } else {
                                break;
                            }
                        }
                    }
                }
                hi_ptr.checked_sub(1)
            }
        };

        match hi_opt {
            Some(hi) if lo <= hi && hi < n => bounds.push((lo, hi)),
            _ => bounds.push((1, 0)),
        }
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
    let mut bounds = Vec::with_capacity(n);
    if n == 0 {
        return Ok(bounds);
    }

    match frame.kind {
        FrameKind::Rows => {
            let n_i128 = n as i128;
            for i in 0..n {
                let ii = i as i128;
                let lo_raw = match frame.start {
                    FrameBound::UnboundedPreceding => 0,
                    FrameBound::Preceding(k) => ii.saturating_sub(i128::from(k)),
                    FrameBound::CurrentRow => ii,
                    FrameBound::Following(k) => ii.saturating_add(i128::from(k)),
                    FrameBound::UnboundedFollowing => n_i128 - 1,
                };
                let hi_raw = match frame.end {
                    FrameBound::UnboundedPreceding => 0,
                    FrameBound::Preceding(k) => ii.saturating_sub(i128::from(k)),
                    FrameBound::CurrentRow => ii,
                    FrameBound::Following(k) => ii.saturating_add(i128::from(k)),
                    FrameBound::UnboundedFollowing => n_i128 - 1,
                };
                if hi_raw < 0 || lo_raw >= n_i128 || lo_raw > hi_raw {
                    bounds.push((1, 0));
                } else {
                    bounds.push((lo_raw.max(0) as usize, hi_raw.min(n_i128 - 1) as usize));
                }
            }
            Ok(bounds)
        }
        FrameKind::Range => {
            let needs_offset = matches!(
                frame.start,
                FrameBound::Preceding(k) | FrameBound::Following(k) if k != 0
            ) || matches!(
                frame.end,
                FrameBound::Preceding(k) | FrameBound::Following(k) if k != 0
            );

            if !needs_offset {
                for i in 0..n {
                    let lo = match frame.start {
                        FrameBound::UnboundedPreceding => 0,
                        FrameBound::CurrentRow
                        | FrameBound::Preceding(0)
                        | FrameBound::Following(0) => peer_start[i],
                        FrameBound::UnboundedFollowing => peer_start[n - 1],
                        _ => unreachable!(),
                    };
                    let hi = match frame.end {
                        FrameBound::UnboundedPreceding => peer_end[0],
                        FrameBound::CurrentRow
                        | FrameBound::Preceding(0)
                        | FrameBound::Following(0) => peer_end[i],
                        FrameBound::UnboundedFollowing => n - 1,
                        _ => unreachable!(),
                    };
                    if lo > hi {
                        bounds.push((1, 0));
                    } else {
                        bounds.push((lo, hi));
                    }
                }
                return Ok(bounds);
            }

            if order_by.len() != 1 {
                return Err(EngineError::InvalidPlan(
                    "RANGE frame with numeric offset requires exactly one ORDER BY column",
                ));
            }
            let key = order_by[0];
            let col = &batch.columns[key.col];
            let desc = key.descending;

            match &col.data {
                ColumnData::FlatI32(_) | ColumnData::FlatI64(_) | ColumnData::FlatI128(_) => {
                    let vals: Vec<Option<i128>> = order
                        .iter()
                        .map(|&r| order_val_as_i128(col, r as usize))
                        .collect();
                    return Ok(compute_range_bounds_i128(
                        &vals, desc, frame, peer_start, peer_end,
                    ));
                }
                ColumnData::FlatF64(_) => {}
                _ => {
                    return Err(EngineError::InvalidPlan(
                        "RANGE frame with numeric offset requires a numeric ORDER BY column",
                    ));
                }
            }

            let vals: Vec<Option<f64>> = order
                .iter()
                .map(|&r| order_val_as_f64(col, r as usize))
                .collect();

            // Two-pointer scan over sorted partition values; both NULL and NaN form peer blocks
            // outside the finite numeric continuum, so finite rows skip leading NULL/NaN blocks
            // and stop before trailing NULL/NaN blocks.
            let mut lo_ptr = 0usize;
            let mut hi_ptr = 0usize;

            for i in 0..n {
                let cur = match vals[i] {
                    Some(v) if !v.is_nan() => v,
                    _ => {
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
                    }
                };

                let lo = match frame.start {
                    FrameBound::UnboundedPreceding => 0,
                    FrameBound::UnboundedFollowing => n - 1,
                    FrameBound::CurrentRow => peer_start[i],
                    FrameBound::Preceding(k) => {
                        let target = if desc { cur + k as f64 } else { cur - k as f64 };
                        while lo_ptr < n {
                            match vals[lo_ptr] {
                                Some(v) if !v.is_nan() => {
                                    let before = if desc { v > target } else { v < target };
                                    if before {
                                        lo_ptr += 1;
                                    } else {
                                        break;
                                    }
                                }
                                _ => {
                                    if lo_ptr < i {
                                        lo_ptr += 1;
                                    } else {
                                        break;
                                    }
                                }
                            }
                        }
                        lo_ptr
                    }
                    FrameBound::Following(k) => {
                        let target = if desc { cur - k as f64 } else { cur + k as f64 };
                        while lo_ptr < n {
                            match vals[lo_ptr] {
                                Some(v) if !v.is_nan() => {
                                    let before = if desc { v > target } else { v < target };
                                    if before {
                                        lo_ptr += 1;
                                    } else {
                                        break;
                                    }
                                }
                                _ => {
                                    if lo_ptr < i {
                                        lo_ptr += 1;
                                    } else {
                                        break;
                                    }
                                }
                            }
                        }
                        lo_ptr
                    }
                };

                let hi_opt: Option<usize> = match frame.end {
                    FrameBound::UnboundedFollowing => Some(n - 1),
                    FrameBound::UnboundedPreceding => Some(0),
                    FrameBound::CurrentRow => Some(peer_end[i]),
                    FrameBound::Preceding(k) => {
                        let target = if desc { cur + k as f64 } else { cur - k as f64 };
                        while hi_ptr < n {
                            match vals[hi_ptr] {
                                Some(v) if !v.is_nan() => {
                                    let within = if desc { v >= target } else { v <= target };
                                    if within {
                                        hi_ptr += 1;
                                    } else {
                                        break;
                                    }
                                }
                                _ => {
                                    if hi_ptr < i {
                                        hi_ptr += 1;
                                    } else {
                                        break;
                                    }
                                }
                            }
                        }
                        hi_ptr.checked_sub(1)
                    }
                    FrameBound::Following(k) => {
                        let target = if desc { cur - k as f64 } else { cur + k as f64 };
                        while hi_ptr < n {
                            match vals[hi_ptr] {
                                Some(v) if !v.is_nan() => {
                                    let within = if desc { v >= target } else { v <= target };
                                    if within {
                                        hi_ptr += 1;
                                    } else {
                                        break;
                                    }
                                }
                                _ => {
                                    if hi_ptr < i {
                                        hi_ptr += 1;
                                    } else {
                                        break;
                                    }
                                }
                            }
                        }
                        hi_ptr.checked_sub(1)
                    }
                };

                match hi_opt {
                    Some(hi) if lo <= hi && hi < n => bounds.push((lo, hi)),
                    _ => bounds.push((1, 0)),
                }
            }
            Ok(bounds)
        }
    }
}
