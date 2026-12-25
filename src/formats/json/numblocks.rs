//! 64-byte SIMD numeric array-of-arrays block scanner (GeoJSON / coordinate lists).

use core::mem::MaybeUninit;

use crate::formats::json::tier::ParserTier;
use crate::kern::json::JsonKernel;
use crate::model::{DemandSink, MAX_SCALAR_LEN, NodeKind, NodeRole, SinkAction, node_flags};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum NumBlockStop {
    None,
    Abort,
    NodeLimit,
    StopOpen,
    StopScalar,
    StopClose,
}

#[inline(always)]
const fn shift_after(x: u64, prev: u64) -> u64 {
    (x << 1) | (prev >> 63)
}

#[inline(always)]
fn number_block_depth_low(low: usize, depth: usize, open: u64, close: u64, closes: usize) -> usize {
    if depth >= low && depth - low >= closes {
        return low;
    }
    let mut cur_low = low;
    let mut level = depth as isize;
    let mut o = open;
    let mut m = close;
    while m != 0 {
        let bit = m & m.wrapping_neg();
        while o != 0 && (o & o.wrapping_neg()) < bit {
            level += 1;
            o &= o - 1;
        }
        level -= 1;
        let v = level.max(0) as usize;
        if v < cur_low {
            cur_low = v;
        }
        m &= m - 1;
    }
    cur_low
}

#[cold]
#[inline(never)]
unsafe fn fill_stack_array_closes(stack: &mut [MaybeUninit<u8>], zeroed: usize, target: usize) {
    // SAFETY: Caller guarantees `zeroed < target <= stack.len()`.
    unsafe {
        for i in zeroed..target {
            stack.get_unchecked_mut(i).write(b']');
        }
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn emit_number_block_fallback<S: DemandSink>(
    sink: &mut S,
    mut regs: S::Regs,
    base: *const u8,
    q: *const u8,
    start: *const u8,
    mut has_dot: bool,
    ends: u64,
    mut dots: u64,
    seps: u64,
    open: u64,
    close: u64,
    mut ev_dep: usize,
) -> (S::Regs, *const u8, NumBlockStop, usize) {
    macro_rules! check_nb_act {
        ($act:expr, $stop_ptr:expr, $stop_kind:expr, $ev_dep:expr) => {
            match $act {
                SinkAction::Continue => {}
                SinkAction::Abort => {
                    return (regs, $stop_ptr, NumBlockStop::Abort, $ev_dep);
                }
                SinkAction::Stop => {
                    return (regs, $stop_ptr, $stop_kind, $ev_dep);
                }
                SinkAction::SkipSubtree | SinkAction::SkipRestOfContainer => {
                    debug_assert!(false, "Skip* returned by sink with CAN_SKIP=false");
                }
            }
        };
    }

    // SAFETY: Caller guarantees valid block masks, `base <= q`, and `q` has 64 readable bytes.
    unsafe {
        let mut num_p = start;
        let mut ev = ends | open | close;
        while ev != 0 {
            let bit = ev & ev.wrapping_neg();
            let x = q.add(ev.trailing_zeros() as usize);
            if (ends & bit) != 0 {
                let low_mask = bit.wrapping_sub(1);
                let is_frac = has_dot || (dots & low_mask) != 0;
                dots &= !low_mask;
                let lo = num_p.offset_from(base) as u64;
                let nlen_usize = x.offset_from(num_p) as usize;
                if nlen_usize > MAX_SCALAR_LEN {
                    return (regs, num_p, NumBlockStop::NodeLimit, ev_dep);
                }
                let nlen = nlen_usize as u32;
                let flags = if is_frac {
                    node_flags::HAS_FRAC_OR_EXP
                } else {
                    let dlen = (nlen as usize) - usize::from(*num_p == b'-');
                    if dlen <= 18 { node_flags::INT_FAST } else { 0 }
                };
                let (r2, act) =
                    sink.on_scalar(regs, lo, nlen, NodeKind::Number, NodeRole::Value, flags);
                regs = r2;
                check_nb_act!(act, x, NumBlockStop::StopScalar, ev_dep);
                has_dot = false;
                if (seps & bit) != 0 {
                    num_p = x.add(1);
                    ev &= ev - 1;
                    continue;
                }
            } else if (open & bit) != 0 {
                num_p = x.add(1);
                has_dot = false;
                ev_dep += 1;
                let (r2, act) = sink.on_open(
                    regs,
                    x.offset_from(base) as u64,
                    NodeKind::Array,
                    NodeRole::Value,
                );
                regs = r2;
                check_nb_act!(act, x.add(1), NumBlockStop::StopOpen, ev_dep);
                ev &= ev - 1;
                continue;
            }
            if (seps & (bit << 1)) != 0 {
                num_p = x.add(2);
                has_dot = false;
            }
            ev_dep -= 1;
            let (r2, act) = sink.on_close(regs, x.offset_from(base) as u64, NodeKind::Array);
            regs = r2;
            check_nb_act!(act, x.add(1), NumBlockStop::StopClose, ev_dep);
            ev &= ev - 1;
        }
        (regs, core::ptr::null(), NumBlockStop::None, ev_dep)
    }
}

/// Entered at `p` (`*p == b']'`, preceded by a digit whose number was already emitted) when inside
/// an array (`1 <= dep <= stack.len()`) and `p[0..3] == b"],["`. Judges 64 B blocks strictly via
/// bitmasks while every byte is in `0-9`, `-`, `.`, `,`, `[`, `]`, and returns
/// `(last_sep, regs, stop_ptr, stop_kind, out_dep)`.
#[inline(always)]
pub(super) unsafe fn run_number_blocks_impl<S: DemandSink, T: ParserTier>(
    p: *const u8,
    base: *const u8,
    end: *const u8,
    mut dep: usize,
    stack: &mut [MaybeUninit<u8>],
    sink: &mut S,
    mut regs: S::Regs,
) -> (*const u8, S::Regs, *const u8, NumBlockStop, usize) {
    let max_depth = stack.len();
    // SAFETY: Caller guarantees `base <= p <= end`, `1 <= dep <= stack.len()`, and `T`'s ISA tier is supported.
    unsafe {
        let mut floor = dep;
        while floor > 1 && dep - floor < 8 && stack.get_unchecked(floor - 1).assume_init() == b']' {
            floor -= 1;
        }
        let mut zeroed = dep;
        let mut q = p;
        let mut last: *const u8 = core::ptr::null();
        let mut prev_digit = 1u64 << 63;
        let mut prev_minus = 0u64;
        let mut prev_dot = 0u64;
        let mut prev_lead_zero = 0u64;
        let mut prev_open = 0u64;
        let mut prev_comma = 0u64;
        let mut prev_close = 0u64;
        let mut frac_carry = 0u64;
        let mut start: *const u8 = core::ptr::null();
        let mut has_dot = false;

        while end.offset_from(q) >= 64 {
            let [digits, minus, dot, comma, open, close, zero] =
                T::Kernel::scan_number_block_masks(q);
            let num = digits | minus | dot;
            let after_digit = shift_after(digits, prev_digit);
            let after_minus = shift_after(minus, prev_minus);
            let after_dot = shift_after(dot, prev_dot);
            let after_num = after_digit | after_minus | after_dot;
            let lead_zero = ((digits & !after_num) | after_minus) & zero;

            let (part, c1) = digits.overflowing_add(after_dot);
            let (sum, c2) = part.overflowing_add(frac_carry);

            let mut bad = !(num | comma | open | close);
            bad |= minus & after_num;
            bad |= after_minus & !digits;
            bad |= dot & !after_digit;
            bad |= after_dot & !digits;
            bad |= shift_after(lead_zero, prev_lead_zero) & digits;
            bad |= sum & !digits & dot;
            bad |= shift_after(open, prev_open) & !(num | open | close);
            bad |= shift_after(comma, prev_comma) & !(num | open);
            bad |= shift_after(close, prev_close) & !(comma | close);
            bad |= after_num & open;

            if bad != 0 || comma == 0 {
                break;
            }
            let block_start_dep = dep;
            let opens = if (open | close) != 0 {
                let opens = open.count_ones() as usize;
                let closes = close.count_ones() as usize;
                if dep + opens > max_depth
                    || number_block_depth_low(floor, dep, open, close, closes) < floor
                {
                    break;
                }
                if zeroed < dep + opens {
                    fill_stack_array_closes(stack, zeroed, dep + opens);
                    zeroed = dep + opens;
                }
                dep = dep + opens - closes;
                opens
            } else {
                0
            };
            let top = 63 - (open | comma | close).leading_zeros() as usize;

            if !S::IS_NOOP {
                if !start.is_null() {
                    start = start.add(((prev_close >> 63) & comma & 1) as usize);
                }
                let ends = after_num & !num & !(u64::from(q == p));
                let seps = open | comma;
                if let Some((r2, act)) = sink.emit_number_block_unchecked(
                    regs, base, q, start, has_dot, ends, dot, seps, open, close, opens,
                ) {
                    regs = r2;
                    if act == SinkAction::Abort {
                        return (core::ptr::null(), regs, q, NumBlockStop::Abort, dep);
                    }
                } else {
                    let (r2, stop_p, stop_kind, out_dep) = emit_number_block_fallback(
                        sink,
                        regs,
                        base,
                        q,
                        start,
                        has_dot,
                        ends,
                        dot,
                        seps,
                        open,
                        close,
                        block_start_dep,
                    );
                    regs = r2;
                    if stop_kind != NumBlockStop::None {
                        return (core::ptr::null(), regs, stop_p, stop_kind, out_dep);
                    }
                }
                start = q.add(top + 1);
                has_dot = top < 63 && (dot & (!0u64 << (top + 1))) != 0;
            }

            last = q.add(top);
            frac_carry = u64::from(c1 || c2);
            prev_digit = digits;
            prev_minus = minus;
            prev_dot = dot;
            prev_lead_zero = lead_zero;
            prev_open = open;
            prev_comma = comma;
            prev_close = close;
            q = q.add(64);
        }
        (last, regs, core::ptr::null(), NumBlockStop::None, dep)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ref_depth_low(low: usize, depth: usize, open: u64, close: u64) -> usize {
        let mut cur_low = low;
        let mut level = depth as isize;
        for bit in 0..64 {
            let mask = 1u64 << bit;
            if (open & mask) != 0 {
                level += 1;
            } else if (close & mask) != 0 {
                level -= 1;
                let v = level.max(0) as usize;
                if v < cur_low {
                    cur_low = v;
                }
            }
        }
        cur_low
    }

    #[test]
    fn sparse_popcount_and_depth_low_match_reference() {
        let masks: &[u64] = &[
            0,
            1,
            1 << 63,
            (1 << 3) | (1 << 40),
            (1 << 0) | (1 << 20) | (1 << 62),
            0x5555_5555_5555_5555,
            0xAAAA_AAAA_AAAA_AAAA,
            0x0F0F_00FF_0000_0101,
        ];
        for &o in masks {
            for &c_raw in masks {
                let c = c_raw & !o;
                let closes = c.count_ones() as usize;
                for low in [0usize, 1, 2, 4] {
                    for depth in [0usize, 1, 2, 3, 5] {
                        assert_eq!(
                            number_block_depth_low(low, depth, o, c, closes),
                            ref_depth_low(low, depth, o, c),
                            "low={low} depth={depth} o={o:#x} c={c:#x}"
                        );
                    }
                }
            }
        }
    }
}
