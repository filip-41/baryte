//! 64-byte SIMD numeric array-of-arrays block scanner (GeoJSON / coordinate lists).

use core::mem::MaybeUninit;

use crate::formats::json::tier::ParserTier;
use crate::kern::json::JsonKernel;
use crate::model::{DemandSink, NodeKind, NodeRole, SinkAction, node_flags};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum NumBlockStop {
    None,
    Abort,
    StopOpen,
    StopScalar,
    StopClose,
}

#[inline(always)]
const fn shift_after(x: u64, prev: u64) -> u64 {
    (x << 1) | (prev >> 63)
}

#[inline(always)]
fn number_block_depth_low(low: usize, depth: usize, open: u64, close: u64) -> usize {
    let closes = close.count_ones() as usize;
    if depth >= low && depth - low >= closes {
        return low;
    }
    let mut cur_low = low;
    let mut level = depth as isize;
    let mut m = close;
    while m != 0 {
        level -= 1;
        let opens_before = (open & (m ^ (m - 1))).count_ones() as isize;
        let v = (level + opens_before).max(0) as usize;
        if v < cur_low {
            cur_low = v;
        }
        m &= m - 1;
    }
    cur_low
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
    macro_rules! check_nb_act {
        ($act:expr, $stop_ptr:expr, $stop_kind:expr, $ev_dep:expr) => {
            match $act {
                SinkAction::Continue => {}
                SinkAction::Abort => {
                    return (
                        core::ptr::null(),
                        regs,
                        $stop_ptr,
                        NumBlockStop::Abort,
                        $ev_dep,
                    );
                }
                SinkAction::Stop => {
                    return (core::ptr::null(), regs, $stop_ptr, $stop_kind, $ev_dep);
                }
                SinkAction::SkipSubtree | SinkAction::SkipRestOfContainer => {
                    debug_assert!(false, "Skip* returned by sink with CAN_SKIP=false");
                }
            }
        };
    }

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
        let mut dot_at: *const u8 = core::ptr::null();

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
            let opens = open.count_ones() as usize;
            let closes = close.count_ones() as usize;
            if dep + opens > max_depth || number_block_depth_low(floor, dep, open, close) < floor {
                break;
            }
            while zeroed < dep + opens {
                stack.get_unchecked_mut(zeroed).write(b']');
                zeroed += 1;
            }
            let block_start_dep = dep;
            dep = dep + opens - closes;
            let top = 63 - (open | comma | close).leading_zeros() as usize;

            if !S::IS_NOOP {
                if !start.is_null() {
                    start = start.add(((prev_close >> 63) & comma & 1) as usize);
                }
                let ends = after_num & !num & !(u64::from(q == p));
                let seps = open | comma;
                let mut num_p = start;
                let mut cur_dot = dot_at;
                let mut dots = dot;
                let mut ev_dep = block_start_dep;
                let mut ev = ends | open | close;
                while ev != 0 {
                    let bit = ev & ev.wrapping_neg();
                    let x = q.add(ev.trailing_zeros() as usize);
                    if (ends & bit) != 0 {
                        if dots != 0 {
                            let d = q.add(dots.trailing_zeros() as usize);
                            if d < x {
                                cur_dot = d;
                                dots &= dots - 1;
                            }
                        }
                        let lo = num_p.offset_from(base) as u64;
                        let nlen = x.offset_from(num_p) as u32;
                        let flags = if !cur_dot.is_null() {
                            node_flags::HAS_FRAC_OR_EXP
                        } else {
                            let dlen = (nlen as usize) - usize::from(*num_p == b'-');
                            if dlen <= 18 { node_flags::INT_FAST } else { 0 }
                        };
                        let (r2, act) = sink.on_scalar(
                            regs,
                            lo,
                            nlen,
                            NodeKind::Number,
                            NodeRole::Value,
                            flags,
                        );
                        regs = r2;
                        check_nb_act!(act, x, NumBlockStop::StopScalar, ev_dep);
                        cur_dot = core::ptr::null();
                        if (seps & bit) != 0 {
                            num_p = x.add(1);
                            ev &= ev - 1;
                            continue;
                        }
                    } else if (open & bit) != 0 {
                        num_p = x.add(1);
                        cur_dot = core::ptr::null();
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
                        cur_dot = core::ptr::null();
                    }
                    ev_dep -= 1;
                    let (r2, act) =
                        sink.on_close(regs, x.offset_from(base) as u64, NodeKind::Array);
                    regs = r2;
                    check_nb_act!(act, x.add(1), NumBlockStop::StopClose, ev_dep);
                    ev &= ev - 1;
                }
                start = q.add(top + 1);
                dot_at = core::ptr::null();
                let tail_dots = if top < 63 {
                    dot & (!0u64 << (top + 1))
                } else {
                    0
                };
                if tail_dots != 0 {
                    dot_at = q.add(63 - tail_dots.leading_zeros() as usize);
                }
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
