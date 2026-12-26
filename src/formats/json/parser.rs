//! Strict RFC 8259 one-pass JSON parser and public `validate`/`build`/`parse` entry points.
//!
//! Design invariants:
//! - Operates directly on raw `(p, end)` pointers with `base` used only when emitting offsets.
//! - Uses `tier::ParserTier` monomorphization so per-ISA helpers and entry points compile with
//!   matching target features (ARM64 NEON, x86-64 V2/V3/V4, Wasm128, Portable).
//! - Carries `dk = (depth << 1) | in_obj` in one register so comma dispatch never reads the
//!   container stack; the stack is read only on container close (`}` / `]`).
//! - Zero-allocation inline stacks up to `INLINE_DEPTH` (1024), spilling to cold `Vec`s up to
//!   `opts.max_depth` (`DEFAULT_MAX_DEPTH = 10_000`).

use alloc::vec::Vec;
use core::mem::MaybeUninit;

use crate::formats::json::common::{
    CANCEL_CHECK_INTERVAL, ParseOptions, dk_close_byte, dk_depth, dk_from_parent, dk_is_obj,
    is_obj_close, is_valid_value_follow, is_ws, pack_dk, push_overflow, scan_literal_ptr,
};
use crate::formats::json::gaps::{GAP_OFF, GAP_TOTAL, MemberGaps, gap_next};
use crate::formats::json::numblocks::NumBlockStop;
use crate::formats::json::scan::{
    INDENT_CLOSE, INDENT_OPEN, INDENT_SAME, IndentState, expect_colon, scan_and_emit_member_key,
    scan_and_emit_number, scan_and_emit_string, skip_ws, skip_ws_after_colon, skip_ws_indent,
};
use crate::formats::json::skip::skip_scalar_or_value;
use crate::formats::json::tier::{ParserTier, dispatch_parser_tier, dispatch_parser_tier_cold};
use crate::host::CancelToken;
use crate::kern::json::JsonKernel;
use crate::kern::{IsaTier, detect_tier};
use crate::model::{
    DemandSink, INLINE_DEPTH, NodeKind, NodeRole, ParseError, ParseErrorKind, SinkAction, TapeSink,
    TreeTape, ValidateSink, node_flags,
};

pub(super) enum MemberRunExit {
    After,
    Value,
    Stop(u64),
    Err(ParseError),
}

struct ParseStacks {
    stack: [MaybeUninit<u8>; INLINE_DEPTH],
    m_stack: [MaybeUninit<u16>; INLINE_DEPTH],
    stack_ovf: Vec<u8>,
    m_stack_ovf: Vec<u16>,
}

impl ParseStacks {
    #[inline(always)]
    fn new() -> Self {
        Self {
            stack: [const { MaybeUninit::uninit() }; INLINE_DEPTH],
            m_stack: [const { MaybeUninit::uninit() }; INLINE_DEPTH],
            stack_ovf: Vec::new(),
            m_stack_ovf: Vec::new(),
        }
    }

    // Overflow push helpers take `&mut Vec` separately (never `&mut ParseStacks`) so LLVM can
    // prove the inline `stack`/`m_stack` arrays never escape into cold `#[inline(never)]` calls.
    #[cold]
    #[inline(never)]
    fn push_ovf_vecs(
        stack_ovf: &mut Vec<u8>,
        m_stack_ovf: Option<(&mut Vec<u16>, u16)>,
        depth: usize,
        max_depth: usize,
        parent_byte: u8,
        off: usize,
    ) -> Result<(), ParseError> {
        if depth >= max_depth {
            return Err(ParseError::new(off, ParseErrorKind::DepthExceeded));
        }
        push_overflow(stack_ovf, parent_byte, off)?;
        if let Some((mv, pm)) = m_stack_ovf {
            push_overflow(mv, pm, off)?;
        }
        Ok(())
    }

    #[inline(always)]
    unsafe fn pop_close(&mut self, depth: usize) -> u8 {
        if depth < INLINE_DEPTH {
            // SAFETY: Caller guarantees `stack[depth]` was initialized on container open.
            unsafe { self.stack.get_unchecked(depth).assume_init() }
        } else {
            self.stack_ovf.pop().unwrap_or(0)
        }
    }

    #[inline(always)]
    unsafe fn pop_m(&mut self, depth: usize) -> usize {
        if depth < INLINE_DEPTH {
            // SAFETY: Caller guarantees `m_stack[depth]` was initialized on object open.
            unsafe { usize::from(self.m_stack.get_unchecked(depth).assume_init()) }
        } else {
            usize::from(self.m_stack_ovf.pop().unwrap_or(GAP_OFF as u16))
        }
    }

    #[inline(always)]
    unsafe fn peek_m(&self, depth: usize) -> usize {
        if depth < INLINE_DEPTH {
            // SAFETY: Caller guarantees `m_stack[depth]` was initialized on object open.
            unsafe { usize::from(self.m_stack.get_unchecked(depth).assume_init()) }
        } else {
            usize::from(*self.m_stack_ovf.last().unwrap_or(&(GAP_OFF as u16)))
        }
    }
}

/// Cold `SinkAction::Stop` follow-byte validation and error classification shared by all
/// completed-value stop sites (keeps cold branches out of hot parser loops).
#[cold]
#[inline(never)]
unsafe fn finish_stop_value(
    np: *const u8,
    base: *const u8,
    end: *const u8,
    dk: usize,
    allow_trailing: bool,
    self_delim: bool,
    stop_err: ParseErrorKind,
) -> Result<u64, ParseError> {
    // SAFETY: Caller guarantees `base <= np <= end`.
    unsafe {
        let off = np.offset_from(base) as usize;
        if np < end && !is_valid_value_follow(*np, dk, allow_trailing, self_delim) {
            let kind = if dk >= 2 {
                ParseErrorKind::UnexpectedByte
            } else if !allow_trailing {
                ParseErrorKind::TrailingBytes
            } else {
                stop_err
            };
            return Err(ParseError::new(off, kind));
        }
        Ok(off as u64)
    }
}

/// Cold handler for `NumBlockStop != None` exits from `run_number_blocks`.
#[cold]
#[inline(never)]
unsafe fn finish_numblocks_stop(
    stop_p: *const u8,
    base: *const u8,
    end: *const u8,
    stop_kind: NumBlockStop,
    out_dep: usize,
    allow_trailing: bool,
) -> Result<u64, ParseError> {
    // SAFETY: Caller guarantees `base <= stop_p <= end` and `stop_kind != NumBlockStop::None`.
    unsafe {
        match stop_kind {
            NumBlockStop::Abort => Err(ParseError::new(
                stop_p.offset_from(base) as usize,
                ParseErrorKind::SinkAborted,
            )),
            NumBlockStop::NodeLimit => Err(ParseError::new(
                stop_p.offset_from(base) as usize,
                ParseErrorKind::NodeLimitExceeded,
            )),
            NumBlockStop::StopOpen => Ok(stop_p.offset_from(base) as u64),
            NumBlockStop::StopScalar | NumBlockStop::StopClose => {
                // Inside `run_number_blocks`, every depth in `floor..=max` is an Array,
                // so `pack_dk(out_dep, false)` is the exact active container `dk`.
                let self_delim = stop_kind == NumBlockStop::StopClose;
                let stop_err = if self_delim {
                    ParseErrorKind::UnexpectedByte
                } else {
                    ParseErrorKind::InvalidNumber
                };
                finish_stop_value(
                    stop_p,
                    base,
                    end,
                    pack_dk(out_dep, false),
                    allow_trailing,
                    self_delim,
                    stop_err,
                )
            }
            NumBlockStop::None => unreachable!(),
        }
    }
}

/// Core 1-pass JSON parser; inlined into ISA-specialized entry points.
/// Guarantees `sink.finish_regs` is invoked on every exit path (success or error).
#[inline(always)]
pub(super) fn parse_core_with_gaps<S: DemandSink, T: ParserTier>(
    gap_slice: &[u8],
    rec_lo: usize,
    rec_hi: usize,
    gaps: &mut MemberGaps,
    sink: &mut S,
    opts: ParseOptions,
) -> Result<u64, ParseError> {
    let mut stacks = ParseStacks::new();
    let regs = sink.init_regs();
    let (regs, res) = parse_core_body::<S, T, false>(
        gap_slice,
        rec_lo,
        rec_hi,
        gaps,
        sink,
        regs,
        &mut stacks,
        opts,
        None,
    );
    sink.finish_regs(regs);
    res
}

/// Fused colon + post-colon whitespace fast path for `":"` and `": "`, returning `None` when
/// slow whitespace or error handling is required.
#[inline(always)]
unsafe fn colon_fast(np: *const u8, end: *const u8) -> Option<*const u8> {
    // SAFETY: Caller guarantees `np <= end`.
    unsafe {
        if end.offset_from(np) > 2 && *np == b':' {
            let b1 = *np.add(1);
            if b1 > b' ' {
                return Some(np.add(1));
            }
            if b1 == b' ' && *np.add(2) > b' ' {
                return Some(np.add(2));
            }
        }
        None
    }
}

/// Whitespace skip for single-line NDJSON fast validation: accepts `' '`, `'\t'`, `'\r'`, and
/// returns `None` immediately on `'\n'` so multi-line JSON records fall back to strict framing.
#[inline(always)]
unsafe fn skip_ws_no_nl(mut p: *const u8, end: *const u8) -> Option<*const u8> {
    // SAFETY: Caller guarantees `p <= end`.
    unsafe {
        if p < end {
            let c = *p;
            if c > b' ' {
                return Some(p);
            }
            if c == b' ' && end.offset_from(p) > 1 && *p.add(1) > b' ' {
                return Some(p.add(1));
            }
        }
        while p < end {
            let c = *p;
            if c == b' ' || c == b'\t' || c == b'\r' {
                p = p.add(1);
            } else if c == b'\n' {
                return None;
            } else {
                return Some(p);
            }
        }
        Some(p)
    }
}

/// Cold slow-colon path when `NO_NL` is enabled: rejects `'\n'` around `':'`.
#[cold]
#[inline(never)]
unsafe fn expect_colon_no_nl(
    np: *const u8,
    base: *const u8,
    end: *const u8,
) -> Result<*const u8, ParseError> {
    // SAFETY: Caller guarantees `base <= np <= end`.
    unsafe {
        let Some(cp) = skip_ws_no_nl(np, end) else {
            return Err(ParseError::new(
                np.offset_from(base) as usize,
                ParseErrorKind::UnexpectedByte,
            ));
        };
        if cp >= end || *cp != b':' {
            return Err(ParseError::new(
                cp.offset_from(base) as usize,
                ParseErrorKind::UnexpectedByte,
            ));
        }
        skip_ws_no_nl(cp.add(1), end).ok_or_else(|| {
            ParseError::new(
                cp.add(1).offset_from(base) as usize,
                ParseErrorKind::UnexpectedByte,
            )
        })
    }
}

struct NdjsonLoop<'a> {
    line_start: usize,
    emitted: u64,
    limit: Option<u64>,
    cancel: &'a dyn CancelToken,
}

/// Single-tier chunk-level NDJSON validator: hoists `ParseStacks` once per chunk, keeps
/// `MemberGaps` warm across lines in `range`, and parses directly without a full-chunk
/// `memchr_delim(b'\n')` pre-scan (enforcing `NO_NL = true` so multi-line records never pass).
/// Falls back to `memchr_delim` + strict single-line re-parse only on trailing whitespace or error.
#[inline(always)]
pub(super) unsafe fn validate_ndjson_chunk_impl<T: ParserTier>(
    src: &[u8],
    range: core::ops::Range<usize>,
    file_offset_base: usize,
    gaps: &mut MemberGaps,
    opts: ParseOptions,
    limit: Option<u64>,
    cancel: &dyn CancelToken,
) -> (u64, Option<ParseError>) {
    let (chunk_lo, chunk_hi) = (range.start, range.end);
    let mut sink = ValidateSink;
    let mut stacks = ParseStacks::new();
    debug_assert!(chunk_lo <= chunk_hi && chunk_hi <= src.len());
    let base = src.as_ptr();
    let (mut pos, mut emitted, mut seen_iters) = (chunk_lo, 0u64, 0u64);
    let fast_opts = ParseOptions {
        max_depth: opts.max_depth,
        allow_bom: false,
        allow_trailing: true,
    };
    let strict_opts = ParseOptions {
        max_depth: opts.max_depth,
        allow_bom: false,
        allow_trailing: false,
    };

    'lines: while pos < chunk_hi {
        if (seen_iters & (CANCEL_CHECK_INTERVAL - 1)) == 0 && cancel.is_cancelled() {
            return (
                emitted,
                Some(ParseError::new(
                    file_offset_base + pos,
                    ParseErrorKind::Cancelled,
                )),
            );
        }
        seen_iters += 1;

        // SAFETY: `pos < chunk_hi <= src.len()`.
        let b0 = unsafe { *base.add(pos) };
        if b0 <= b' ' {
            if b0 == b'\n' {
                pos += 1;
                continue;
            }
            let mut q = pos;
            while q < chunk_hi {
                // SAFETY: `q < chunk_hi <= src.len()`.
                let c = unsafe { *base.add(q) };
                if c == b'\n' {
                    pos = q + 1;
                    continue 'lines;
                }
                if c != b' ' && c != b'\t' && c != b'\r' {
                    break;
                }
                q += 1;
            }
            if q == chunk_hi {
                break;
            }
        }

        let mut nd = NdjsonLoop {
            line_start: pos,
            emitted,
            limit,
            cancel,
        };
        let (_, res) = parse_core_body::<ValidateSink, T, true>(
            src,
            nd.line_start,
            chunk_hi,
            gaps,
            &mut sink,
            (),
            &mut stacks,
            fast_opts,
            Some(&mut nd),
        );
        emitted = nd.emitted;
        let cur_line_start = nd.line_start;

        let (mut fast_end, mut fast_next) = (None, None);
        match res {
            Ok(u64::MAX) => {
                pos = cur_line_start;
                if let Some(lim) = limit
                    && emitted >= lim
                {
                    break;
                }
                continue 'lines;
            }
            Ok(end_p_u64) => {
                let end_p = end_p_u64 as usize;
                if end_p < chunk_hi {
                    // SAFETY: `end_p < chunk_hi <= src.len()`.
                    let b = unsafe { *base.add(end_p) };
                    if b == b'\n' {
                        fast_next = Some(end_p + 1);
                    } else if b == b'\r' && end_p + 1 < chunk_hi {
                        // SAFETY: `end_p + 1 < chunk_hi <= src.len()`.
                        if unsafe { *base.add(end_p + 1) } == b'\n' {
                            fast_next = Some(end_p + 2);
                        }
                    }
                } else if end_p == chunk_hi {
                    fast_next = Some(chunk_hi);
                }
                fast_end = Some(end_p);
            }
            Err(e) if e.kind == ParseErrorKind::Cancelled => {
                return (
                    emitted,
                    Some(ParseError::new(
                        file_offset_base + cur_line_start,
                        ParseErrorKind::Cancelled,
                    )),
                );
            }
            Err(_) => {
                stacks.stack_ovf.clear();
                stacks.m_stack_ovf.clear();
            }
        }

        let line_start = cur_line_start;
        if let Some(next_pos) = fast_next {
            pos = next_pos;
        } else {
            // Cold fallback: trailing spaces/tabs before `\n`, or malformed / multi-line record.
            // SAFETY: `line_start < chunk_hi <= src.len()` and caller verified `T`'s ISA tier.
            let (rec_end, next_pos) = unsafe {
                match T::Kernel::memchr_delim(src.get_unchecked(line_start..chunk_hi), b'\n') {
                    Some(rel) => {
                        let nl = line_start + rel;
                        let re = nl - usize::from(nl > line_start && *base.add(nl - 1) == b'\r');
                        (re, nl + 1)
                    }
                    None => (chunk_hi, chunk_hi),
                }
            };
            pos = next_pos;
            let trailing_ws_ok = fast_end
                .is_some_and(|ep| ep <= rec_end && src[ep..rec_end].iter().all(|&b| is_ws(b)));
            if !trailing_ws_ok {
                // SAFETY: Caller verified `T`'s ISA tier.
                let exact = unsafe {
                    T::parse_entry_with_gaps(src, line_start, rec_end, gaps, &mut sink, strict_opts)
                };
                if let Err(mut e) = exact {
                    e.offset = e
                        .offset
                        .saturating_add((file_offset_base + line_start) as u64);
                    return (emitted, Some(e));
                }
            }
        }

        emitted += 1;
        if let Some(lim) = limit
            && emitted >= lim
        {
            break;
        }
    }

    (emitted, None)
}

/// Dedicated out-of-line tight loop for flush wide/non-repeating object members (`m >= GAP_TOTAL`,
/// `!S::CAN_SKIP`). Keeping it out-of-line lets LLVM hoist all SWAR constants into registers.
#[inline(always)]
pub(super) unsafe fn run_member_run_impl<S: DemandSink, T: ParserTier>(
    mut p: *const u8,
    base: *const u8,
    end: *const u8,
    mut m: usize,
    mut ind: IndentState,
    sink: &mut S,
    mut regs: S::Regs,
) -> (*const u8, usize, IndentState, S::Regs, MemberRunExit) {
    // SAFETY: Caller guarantees `base <= p < end`, `*p == b'"'`, inside an object (`dk >= 3`).
    unsafe {
        let src_len = end.offset_from(base) as usize;
        macro_rules! check_val_act {
            ($vact:expr, $vnp:expr, $self_delim:expr, $stop_err:expr) => {
                if $vact != SinkAction::Continue {
                    if $vact == SinkAction::Abort {
                        return (
                            $vnp,
                            m,
                            ind,
                            regs,
                            MemberRunExit::Err(ParseError::new(
                                $vnp.offset_from(base) as usize,
                                ParseErrorKind::SinkAborted,
                            )),
                        );
                    }
                    if $vact == SinkAction::Stop {
                        return match finish_stop_value(
                            $vnp,
                            base,
                            end,
                            3,
                            false,
                            $self_delim,
                            $stop_err,
                        ) {
                            Ok(off) => ($vnp, m, ind, regs, MemberRunExit::Stop(off)),
                            Err(e) => ($vnp, m, ind, regs, MemberRunExit::Err(e)),
                        };
                    }
                }
            };
        }

        loop {
            let (np, nr, act) = match scan_and_emit_member_key::<S, T>(p, base, end, sink, regs) {
                Ok(v) => v,
                Err(e) => return (p, m, ind, regs, MemberRunExit::Err(e)),
            };
            regs = nr;
            let key_end_off = np.offset_from(base) as usize;
            if act == SinkAction::Abort {
                return (
                    np,
                    m,
                    ind,
                    regs,
                    MemberRunExit::Err(ParseError::new(key_end_off, ParseErrorKind::SinkAborted)),
                );
            }
            if act == SinkAction::Stop {
                return (np, m, ind, regs, MemberRunExit::Stop(key_end_off as u64));
            }
            p = np;
            m = gap_next(m);
            p = match expect_colon::<T>(p, base, end) {
                Ok(np) => np,
                Err(e) => return (p, m, ind, regs, MemberRunExit::Err(e)),
            };
            if p >= end {
                return (
                    p,
                    m,
                    ind,
                    regs,
                    MemberRunExit::Err(ParseError::new(src_len, ParseErrorKind::UnexpectedEof)),
                );
            }
            let vb = *p;
            if vb == b'-' || vb.wrapping_sub(b'0') < 10 {
                let (vnp, r3, vact) = match scan_and_emit_number(p, base, end, false, sink, regs) {
                    Ok(v) => v,
                    Err(e) => return (p, m, ind, regs, MemberRunExit::Err(e)),
                };
                regs = r3;
                check_val_act!(vact, vnp, false, ParseErrorKind::InvalidNumber);
                p = vnp;
            } else if vb == b'"' {
                let (vnp, vnr, vact, _) =
                    match scan_and_emit_string::<S, T>(p, base, end, sink, regs, NodeRole::Value) {
                        Ok(v) => v,
                        Err(e) => return (p, m, ind, regs, MemberRunExit::Err(e)),
                    };
                regs = vnr;
                check_val_act!(vact, vnp, true, ParseErrorKind::UnexpectedByte);
                p = vnp;
            } else if vb == b't' || vb == b'f' || vb == b'n' {
                let (vnp, kind) = match scan_literal_ptr(p, end) {
                    Ok(v) => v,
                    Err((ep, kind)) => {
                        return (
                            p,
                            m,
                            ind,
                            regs,
                            MemberRunExit::Err(ParseError::new(
                                ep.offset_from(base) as usize,
                                kind,
                            )),
                        );
                    }
                };
                let lo = p.offset_from(base) as u64;
                let llen = vnp.offset_from(p) as u32;
                let (r3, vact) = sink.on_scalar(regs, lo, llen, kind, NodeRole::Value, 0);
                regs = r3;
                check_val_act!(vact, vnp, false, ParseErrorKind::InvalidLiteral);
                p = vnp;
            } else {
                p = skip_ws_after_colon::<T>(p, end);
                return (p, m, ind, regs, MemberRunExit::Value);
            }
            if p < end && *p == b',' {
                p = p.add(1);
                if p < end && *p == b'"' {
                    continue;
                }
                if p >= end {
                    return (
                        p,
                        m,
                        ind,
                        regs,
                        MemberRunExit::Err(ParseError::new(src_len, ParseErrorKind::UnexpectedEof)),
                    );
                }
                (p, ind) = skip_ws_indent::<T, INDENT_SAME>(p, end, ind);
                if p >= end {
                    return (
                        p,
                        m,
                        ind,
                        regs,
                        MemberRunExit::Err(ParseError::new(src_len, ParseErrorKind::UnexpectedEof)),
                    );
                }
                if *p == b'"' {
                    continue;
                }
                return (
                    p,
                    m,
                    ind,
                    regs,
                    MemberRunExit::Err(ParseError::new(
                        p.offset_from(base) as usize,
                        ParseErrorKind::UnexpectedByte,
                    )),
                );
            }
            return (p, m, ind, regs, MemberRunExit::After);
        }
    }
}

/// Scans consecutive `b'['` bytes starting at `p` (up to `limit`) while writing `b']'` into `dst`,
/// avoiding `memset` calls and register spills in `parse_core_body` for `ValidateSink`.
#[inline(never)]
unsafe fn scan_and_fill_open_brackets(p: *const u8, dst: *mut u8, limit: usize) -> usize {
    const ALL_OPEN: u64 = 0x5B5B_5B5B_5B5B_5B5B;
    const ALL_CLOSE: u64 = 0x5D5D_5D5D_5D5D_5D5D;
    let mut n = 0usize;
    // SAFETY: Caller guarantees `limit` readable bytes at `p` and `limit` writable bytes at `dst`.
    unsafe {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
        {
            use core::arch::aarch64::*;
            let v_open = vdupq_n_u8(b'[');
            let v_close = vdupq_n_u8(b']');
            while n + 64 <= limit {
                let d0 = veorq_u8(vld1q_u8(p.add(n)), v_open);
                let d1 = veorq_u8(vld1q_u8(p.add(n + 16)), v_open);
                let d2 = veorq_u8(vld1q_u8(p.add(n + 32)), v_open);
                let d3 = veorq_u8(vld1q_u8(p.add(n + 48)), v_open);
                if vmaxvq_u8(vorrq_u8(vorrq_u8(d0, d1), vorrq_u8(d2, d3))) != 0 {
                    break;
                }
                vst1q_u8(dst.add(n), v_close);
                vst1q_u8(dst.add(n + 16), v_close);
                vst1q_u8(dst.add(n + 32), v_close);
                vst1q_u8(dst.add(n + 48), v_close);
                n += 64;
            }
            while n + 16 <= limit {
                let d0 = veorq_u8(vld1q_u8(p.add(n)), v_open);
                if vmaxvq_u8(d0) != 0 {
                    break;
                }
                vst1q_u8(dst.add(n), v_close);
                n += 16;
            }
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", not(miri))))]
        {
            const ALL_OPEN_16: u128 = 0x5B5B_5B5B_5B5B_5B5B_5B5B_5B5B_5B5B_5B5B;
            const ALL_CLOSE_16: u128 = 0x5D5D_5D5D_5D5D_5D5D_5D5D_5D5D_5D5D_5D5D;
            while n + 16 <= limit {
                let diff = u128::from_le(p.add(n).cast::<u128>().read_unaligned()) ^ ALL_OPEN_16;
                if diff != 0 {
                    break;
                }
                dst.add(n).cast::<u128>().write_unaligned(ALL_CLOSE_16);
                n += 16;
            }
        }
        while n + 8 <= limit {
            let diff = u64::from_le(p.add(n).cast::<u64>().read_unaligned()) ^ ALL_OPEN;
            dst.add(n).cast::<u64>().write_unaligned(ALL_CLOSE);
            if diff != 0 {
                return n + (diff.trailing_zeros() >> 3) as usize;
            }
            n += 8;
        }
        while n < limit && *p.add(n) == b'[' {
            *dst.add(n) = b']';
            n += 1;
        }
    }
    n
}

/// Counts consecutive `b']'` closes for `ValidateSink` where both `p[i]` and `stack[depth - 1 - i]`
/// equal `b']'`, so after advancing `p += n` and `depth -= n` the active `close_ch` remains `b']'`.
#[inline(never)]
unsafe fn count_close_brackets_noop(
    p: *const u8,
    stack: *const u8,
    depth: usize,
    rem: usize,
) -> usize {
    const ALL_CLOSE: u64 = 0x5D5D_5D5D_5D5D_5D5D;
    let limit = depth.min(rem);
    let mut n = 0usize;
    // SAFETY: Caller guarantees `rem` readable bytes at `p` and `depth` initialized bytes at `stack`.
    unsafe {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
        {
            use core::arch::aarch64::*;
            let v_close = vdupq_n_u8(b']');
            while n + 64 <= limit {
                let sp = stack.add(depth - n - 64);
                let p0 = veorq_u8(vld1q_u8(p.add(n)), v_close);
                let p1 = veorq_u8(vld1q_u8(p.add(n + 16)), v_close);
                let p2 = veorq_u8(vld1q_u8(p.add(n + 32)), v_close);
                let p3 = veorq_u8(vld1q_u8(p.add(n + 48)), v_close);
                let s0 = veorq_u8(vld1q_u8(sp), v_close);
                let s1 = veorq_u8(vld1q_u8(sp.add(16)), v_close);
                let s2 = veorq_u8(vld1q_u8(sp.add(32)), v_close);
                let s3 = veorq_u8(vld1q_u8(sp.add(48)), v_close);
                let dp = vorrq_u8(vorrq_u8(p0, p1), vorrq_u8(p2, p3));
                let ds = vorrq_u8(vorrq_u8(s0, s1), vorrq_u8(s2, s3));
                if vmaxvq_u8(vorrq_u8(dp, ds)) != 0 {
                    break;
                }
                n += 64;
            }
            while n + 16 <= limit {
                let d0 = veorq_u8(vld1q_u8(p.add(n)), v_close);
                let s0 = veorq_u8(vld1q_u8(stack.add(depth - n - 16)), v_close);
                if vmaxvq_u8(vorrq_u8(d0, s0)) != 0 {
                    break;
                }
                n += 16;
            }
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", not(miri))))]
        {
            const ALL_CLOSE_16: u128 = 0x5D5D_5D5D_5D5D_5D5D_5D5D_5D5D_5D5D_5D5D;
            while n + 16 <= limit {
                let pw = p.add(n).cast::<u128>().read_unaligned();
                let sw = stack.add(depth - n - 16).cast::<u128>().read_unaligned();
                if (pw ^ ALL_CLOSE_16) | (sw ^ ALL_CLOSE_16) != 0 {
                    break;
                }
                n += 16;
            }
        }
        while n + 8 <= limit {
            let pw = u64::from_le(p.add(n).cast::<u64>().read_unaligned());
            let sw = u64::from_be(stack.add(depth - n - 8).cast::<u64>().read_unaligned());
            let diff = (pw ^ ALL_CLOSE) | (sw ^ ALL_CLOSE);
            if diff != 0 {
                return n + (diff.trailing_zeros() >> 3) as usize;
            }
            n += 8;
        }
        while n < limit && *p.add(n) == b']' && *stack.add(depth - n - 1) == b']' {
            n += 1;
        }
    }
    n
}

/// Counts consecutive `b'['` bytes starting at `p`, up to `limit` (using 16/8-byte SWAR).
#[inline(always)]
unsafe fn count_open_brackets(p: *const u8, limit: usize) -> usize {
    const ALL_OPEN_16: u128 = 0x5B5B_5B5B_5B5B_5B5B_5B5B_5B5B_5B5B_5B5B;
    const ALL_OPEN: u64 = 0x5B5B_5B5B_5B5B_5B5B;
    let mut n = 0usize;
    // SAFETY: Caller guarantees `limit` readable bytes at `p`.
    unsafe {
        while n + 16 <= limit {
            let diff = u128::from_le(p.add(n).cast::<u128>().read_unaligned()) ^ ALL_OPEN_16;
            if diff != 0 {
                return n + (diff.trailing_zeros() >> 3) as usize;
            }
            n += 16;
        }
        if n + 8 <= limit {
            let diff = u64::from_le(p.add(n).cast::<u64>().read_unaligned()) ^ ALL_OPEN;
            if diff != 0 {
                return n + (diff.trailing_zeros() >> 3) as usize;
            }
            n += 8;
        }
        while n < limit && *p.add(n) == b'[' {
            n += 1;
        }
    }
    n
}

/// Dedicated out-of-line tight loop for consecutive array opens (`[[[[`) within `fast_depth`.
/// Passes/returns `S::Regs` by value so `parse_core_body` never spills `TapeRegs` to the stack.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn run_open_run<S: DemandSink>(
    p: *const u8,
    base: *const u8,
    end: *const u8,
    depth: usize,
    fast_depth: usize,
    stacks: &mut ParseStacks,
    sink: &mut S,
    regs: S::Regs,
) -> (*const u8, usize, S::Regs, SinkAction) {
    // SAFETY: Caller guarantees `base <= p < end`, `*p == b'['`, `depth < fast_depth <= INLINE_DEPTH`,
    // and `stacks.stack[depth]` already stores the outer parent close byte.
    unsafe {
        let limit = (fast_depth - depth).min(end.offset_from(p) as usize);
        let count = count_open_brackets(p, limit);
        debug_assert!(count >= 1);
        if count > 1 {
            core::ptr::write_bytes(
                stacks.stack.as_mut_ptr().add(depth + 1).cast::<u8>(),
                b']',
                count - 1,
            );
        }
        let (regs, act, done) = sink.open_array_run(regs, p.offset_from(base) as u64, count);
        assert!(
            done >= 1 && done <= count,
            "DemandSink::open_array_run returned out-of-range done={done} for count={count}"
        );
        if act == SinkAction::Abort {
            return (p.add(done - 1), pack_dk(depth + done, false), regs, act);
        }
        (p.add(done), pack_dk(depth + done, false), regs, act)
    }
}

/// Dedicated out-of-line tight loop for consecutive container closes (`]` / `}`) within
/// `INLINE_DEPTH`. Passes/returns `S::Regs` by value and delegates to `close_inline_run`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn run_close_run<S: DemandSink>(
    p: *const u8,
    base: *const u8,
    end: *const u8,
    dk: usize,
    mut m: usize,
    stacks: &ParseStacks,
    sink: &mut S,
    mut regs: S::Regs,
) -> (*const u8, usize, usize, S::Regs, SinkAction) {
    const ALL_CLOSE: u64 = 0x5D5D_5D5D_5D5D_5D5D;
    // SAFETY: Caller guarantees `base <= p < end`, `1 <= dk_depth(dk) <= INLINE_DEPTH`, and
    // `*p == dk_close_byte(dk)`.
    unsafe {
        let mut cur_p = p;
        let mut depth = dk_depth(dk);
        let mut close_ch = dk_close_byte(dk);

        if close_ch == b']' && depth >= 8 && end.offset_from(cur_p) >= 8 {
            let mut run = 0usize;
            while depth - run >= 8 && end.offset_from(cur_p.add(run)) >= 8 {
                let pw = cur_p.add(run).cast::<u64>().read_unaligned();
                let sw = stacks
                    .stack
                    .as_ptr()
                    .add(depth - run - 8)
                    .cast::<u64>()
                    .read_unaligned();
                if (pw ^ ALL_CLOSE) | (sw ^ ALL_CLOSE) != 0 {
                    break;
                }
                run += 8;
            }
            if run > 0 {
                let (r2, act, done) =
                    sink.close_array_run(regs, cur_p.offset_from(base) as u64, run);
                assert!(
                    done <= run && done <= depth,
                    "DemandSink::close_array_run returned out-of-range done={done} for run={run}, depth={depth}"
                );
                regs = r2;
                cur_p = cur_p.add(done);
                depth -= done;
                close_ch = b']';
                if act != SinkAction::Continue || depth == 0 || cur_p >= end || *cur_p != b']' {
                    return (cur_p, dk_from_parent(depth, close_ch), m, regs, act);
                }
            }
        }

        let before_inline = cur_p;
        let mut can_step = true;
        let (regs, act) = sink.close_inline_run(regs, || {
            assert!(
                can_step && depth > 0 && cur_p < end,
                "DemandSink::close_inline_run stepped past available closes"
            );
            let off = cur_p.offset_from(base) as u64;
            let is_obj = is_obj_close(close_ch);
            let kind = if is_obj {
                NodeKind::Object
            } else {
                NodeKind::Array
            };
            depth -= 1;
            cur_p = cur_p.add(1);
            if is_obj {
                m = usize::from(stacks.m_stack.get_unchecked(depth).assume_init());
            }
            close_ch = stacks.stack.get_unchecked(depth).assume_init();
            let more = depth > 0 && cur_p < end && *cur_p == close_ch;
            can_step = more;
            (off, kind, more)
        });
        assert!(
            cur_p > before_inline && cur_p > p,
            "DemandSink::close_inline_run returned without consuming a close"
        );
        (cur_p, dk_from_parent(depth, close_ch), m, regs, act)
    }
}

/// Cold close loop when nesting depth exceeds `INLINE_DEPTH`.
/// Takes `&stack`/`&m_stack` and `&mut *_ovf` separately (never `&mut ParseStacks`) so LLVM
/// proves the inline arrays do not escape as mutable into cold calls.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn run_close_overflow<S: DemandSink>(
    mut p: *const u8,
    base: *const u8,
    end: *const u8,
    dk: usize,
    mut m: usize,
    stack: &[MaybeUninit<u8>; INLINE_DEPTH],
    m_stack: &[MaybeUninit<u16>; INLINE_DEPTH],
    stack_ovf: &mut Vec<u8>,
    m_stack_ovf: &mut Vec<u16>,
    sink: &mut S,
    mut r: S::Regs,
) -> (*const u8, usize, usize, S::Regs, SinkAction) {
    // SAFETY: Caller guarantees `base <= p < end`, `dk_depth(dk) > INLINE_DEPTH`, and
    // `*p == dk_close_byte(dk)`.
    unsafe {
        let mut depth = dk_depth(dk);
        let mut close_ch = dk_close_byte(dk);
        loop {
            let is_obj = is_obj_close(close_ch);
            let kind = if is_obj {
                NodeKind::Object
            } else {
                NodeKind::Array
            };
            let (r2, act) = sink.on_close(r, p.offset_from(base) as u64, kind);
            r = r2;
            depth -= 1;
            p = p.add(1);
            if is_obj {
                m = if depth < INLINE_DEPTH {
                    usize::from(m_stack.get_unchecked(depth).assume_init())
                } else {
                    usize::from(m_stack_ovf.pop().unwrap_or(GAP_OFF as u16))
                };
            }
            close_ch = if depth < INLINE_DEPTH {
                stack.get_unchecked(depth).assume_init()
            } else {
                stack_ovf.pop().unwrap_or(0)
            };
            if act != SinkAction::Continue || depth == 0 || p >= end || *p != close_ch {
                return (p, dk_from_parent(depth, close_ch), m, r, act);
            }
        }
    }
}

struct SkipRestOut<R> {
    p: *const u8,
    dk: usize,
    m: usize,
    regs: R,
    early: Option<Result<u64, ParseError>>,
}

/// Cold `SinkAction::SkipRestOfContainer` drain loop (only instantiated when `S::CAN_SKIP`).
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn skip_rest_of_containers<S: DemandSink, T: ParserTier>(
    mut p: *const u8,
    base: *const u8,
    end: *const u8,
    mut dk: usize,
    mut m: usize,
    max_depth: usize,
    allow_trailing: bool,
    stacks: &mut ParseStacks,
    sink: &mut S,
    mut regs: S::Regs,
) -> SkipRestOut<S::Regs> {
    // SAFETY: Caller guarantees `base <= p <= end`, `S::CAN_SKIP`, and `T`'s ISA tier is supported.
    unsafe {
        while dk >= 2 {
            let is_obj = dk_is_obj(dk);
            let close_p = match T::skip_json_rest_of_container(
                p,
                base,
                end,
                is_obj,
                dk_depth(dk),
                max_depth,
                true,
            ) {
                Ok(cp) => cp,
                Err(e) => {
                    return SkipRestOut {
                        p,
                        dk,
                        m,
                        regs,
                        early: Some(Err(e)),
                    };
                }
            };
            let depth = dk_depth(dk) - 1;
            let close_ch = stacks.pop_close(depth);
            if is_obj {
                m = stacks.pop_m(depth);
            }
            dk = dk_from_parent(depth, close_ch);
            let kind = if is_obj {
                NodeKind::Object
            } else {
                NodeKind::Array
            };
            let (r2, act) = sink.on_close(regs, close_p.offset_from(base) as u64, kind);
            regs = r2;
            p = close_p.add(1);
            match act {
                SinkAction::Continue => break,
                SinkAction::SkipRestOfContainer => continue,
                SinkAction::Abort => {
                    return SkipRestOut {
                        p,
                        dk,
                        m,
                        regs,
                        early: Some(Err(ParseError::new(
                            p.offset_from(base) as usize,
                            ParseErrorKind::SinkAborted,
                        ))),
                    };
                }
                SinkAction::Stop => {
                    let res = finish_stop_value(
                        p,
                        base,
                        end,
                        dk,
                        allow_trailing,
                        true,
                        ParseErrorKind::UnexpectedByte,
                    );
                    return SkipRestOut {
                        p,
                        dk,
                        m,
                        regs,
                        early: Some(res),
                    };
                }
                SinkAction::SkipSubtree => {
                    debug_assert!(false, "SkipSubtree is invalid on on_close");
                    break;
                }
            }
        }
        SkipRestOut {
            p,
            dk,
            m,
            regs,
            early: None,
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn parse_core_body<S: DemandSink, T: ParserTier, const NO_NL: bool>(
    gap_slice: &[u8],
    rec_lo: usize,
    rec_hi: usize,
    gaps: &mut MemberGaps,
    sink: &mut S,
    mut regs: S::Regs,
    stacks: &mut ParseStacks,
    opts: ParseOptions,
    mut ndjson: Option<&mut NdjsonLoop<'_>>,
) -> (S::Regs, Result<u64, ParseError>) {
    // Hot register state carried through `'val` and `'after`:
    //   p    - current read cursor in `base..=end`
    //   dk   - `(depth << 1) | in_obj` (container depth + object/array bit)
    //   m    - active `MemberGaps` slot (`< GAP_TOTAL` live, `>= GAP_TOTAL` dormant/off)
    //   ind  - predicted indentation (`IndentState`)
    //   regs - sink cursor state (`S::Regs`, kept in registers by value)
    debug_assert!(rec_lo <= rec_hi && rec_hi <= gap_slice.len());
    gaps.ensure_slice(gap_slice);
    let src_len = rec_hi - rec_lo;
    let max_depth = opts.max_depth;
    let fast_depth = max_depth.min(INLINE_DEPTH);
    let gap_base = gap_slice.as_ptr();
    // SAFETY: `rec_lo <= rec_hi <= gap_slice.len()`; deriving `base` and `end` from `gap_base`
    // preserves `gap_slice`'s full read provenance for `MemberGaps::match_slot` across NDJSON lines.
    let (base, end, gap_end) = unsafe {
        (
            gap_base.add(rec_lo),
            gap_base.add(rec_hi),
            gap_base.add(gap_slice.len()),
        )
    };
    let start_off = if opts.allow_bom && gap_slice[rec_lo..rec_hi].starts_with(&[0xEF, 0xBB, 0xBF])
    {
        3
    } else {
        0
    };
    let mut p = if NO_NL {
        // SAFETY: `start_off <= src_len`.
        let Some(np) = (unsafe { skip_ws_no_nl(base.add(start_off), end) }) else {
            return (
                regs,
                Err(ParseError::new(start_off, ParseErrorKind::UnexpectedByte)),
            );
        };
        np
    } else {
        // SAFETY: `start_off <= src_len` and `T`'s ISA tier is verified by caller.
        unsafe { skip_ws::<T>(base.add(start_off), end) }
    };
    if p >= end {
        // SAFETY: `p` is within `base..=end`.
        return (
            regs,
            Err(ParseError::new(
                unsafe { p.offset_from(base) as usize },
                ParseErrorKind::Empty,
            )),
        );
    }

    let mut dk = 0usize;
    let mut ind = IndentState::START;
    let mut skip_rest = false;
    let mut m = if gap_slice.len() >= 128 {
        GAP_TOTAL
    } else {
        GAP_OFF
    };
    stacks.stack[0].write(0);
    let root_close: u64;

    // Handles `SinkAction` after a completed scalar value or container close.
    macro_rules! handle_done_act {
        ($act:expr, $np:expr, $self_delim:expr, $stop_err:expr) => {
            if $act != SinkAction::Continue {
                match $act {
                    SinkAction::Abort => {
                        return (
                            regs,
                            Err(ParseError::new(
                                $np.offset_from(base) as usize,
                                ParseErrorKind::SinkAborted,
                            )),
                        );
                    }
                    SinkAction::Stop => {
                        // Hot inline path for skipping sinks (e.g. relaxed projected NDJSON
                        // early line-skip): inside a container (`dk >= 2`), a comma or closing
                        // delimiter immediately validates the stopped value without a cold call.
                        if S::CAN_SKIP
                            && dk >= 2
                            && $np < end
                            && (*$np == b',' || *$np == dk_close_byte(dk))
                        {
                            return (regs, Ok($np.offset_from(base) as u64));
                        }
                        return (
                            regs,
                            finish_stop_value(
                                $np,
                                base,
                                end,
                                dk,
                                opts.allow_trailing,
                                $self_delim,
                                $stop_err,
                            ),
                        );
                    }
                    SinkAction::SkipRestOfContainer => {
                        debug_assert!(S::CAN_SKIP, "SkipRestOfContainer requires CAN_SKIP = true");
                        if S::CAN_SKIP && dk >= 2 {
                            skip_rest = true;
                        }
                    }
                    SinkAction::SkipSubtree => {
                        debug_assert!(false, "SkipSubtree is invalid on scalar Value or on_close");
                    }
                    SinkAction::Continue => {}
                }
            }
        };
    }

    // Handles `SinkAction` after `on_open` for `{` or `[`.
    macro_rules! handle_open_act {
        ($act:expr, $kind:expr, $depth:expr, $restore_m:expr, $on_skip:block) => {
            if $act != SinkAction::Continue {
                match $act {
                    SinkAction::Abort => {
                        return (
                            regs,
                            Err(ParseError::new(
                                p.offset_from(base) as usize,
                                ParseErrorKind::SinkAborted,
                            )),
                        );
                    }
                    SinkAction::Stop => {
                        return (regs, Ok(p.add(1).offset_from(base) as u64));
                    }
                    SinkAction::SkipSubtree | SinkAction::SkipRestOfContainer => {
                        debug_assert!(S::CAN_SKIP, "Skip* requires CAN_SKIP = true");
                        if S::CAN_SKIP {
                            let parent_close = stacks.pop_close($depth);
                            if $restore_m {
                                m = stacks.pop_m($depth);
                            }
                            dk = dk_from_parent($depth, parent_close);
                            let close_p = match T::skip_json_rest_of_container(
                                p.add(1),
                                base,
                                end,
                                $kind == NodeKind::Object,
                                $depth + 1,
                                max_depth,
                                false,
                            ) {
                                Ok(cp) => cp,
                                Err(e) => return (regs, Err(e)),
                            };
                            p = close_p.add(1);
                            $on_skip
                        }
                    }
                    SinkAction::Continue => {}
                }
            }
        };
    }

    // Handles `SinkAction` after `on_scalar(Key)` (Abort/Stop return; Skip* validates+skips value).
    macro_rules! handle_key_act {
        ($act:expr, $err_off:expr, $on_skip:block, $on_cont:block) => {
            match $act {
                SinkAction::Continue => $on_cont,
                SinkAction::Abort => {
                    return (
                        regs,
                        Err(ParseError::new($err_off, ParseErrorKind::SinkAborted)),
                    );
                }
                SinkAction::Stop => {
                    return (regs, Ok($err_off as u64));
                }
                SinkAction::SkipSubtree | SinkAction::SkipRestOfContainer => {
                    debug_assert!(S::CAN_SKIP, "Skip* requires CAN_SKIP = true");
                    if S::CAN_SKIP {
                        p = match skip_scalar_or_value::<T>(p, base, end, dk, max_depth) {
                            Ok(np) => np,
                            Err(e) => return (regs, Err(e)),
                        };
                        if $act == SinkAction::SkipRestOfContainer {
                            skip_rest = true;
                        }
                        $on_skip
                    } else {
                        $on_cont
                    }
                }
            }
        };
    }

    // Attempts `MemberGaps::match_slot` for the current object slot, emitting the key on hit.
    macro_rules! try_match_gap {
        ($val_lbl:lifetime, $advance_open_ind:expr, $on_skip:block) => {
            if S::IS_NOOP {
                if m < GAP_TOTAL
                    && let Some((val_p, _, has_nl)) =
                        gaps.match_slot_validate::<T>(m, p, end, gap_base)
                {
                    if !NO_NL && $advance_open_ind && has_nl {
                        ind = ind.advance_open();
                    }
                    m = gap_next(m);
                    p = val_p;
                    continue $val_lbl;
                }
            } else if m < GAP_TOTAL
                && let Some((val_p, _, key_lo, key_len, has_nl)) =
                    gaps.match_slot::<T>(m, p, base, end, gap_base, gap_end)
            {
                if $advance_open_ind && has_nl {
                    ind = ind.advance_open();
                }
                let (r2, act) = sink.on_scalar(
                    regs,
                    key_lo,
                    key_len,
                    NodeKind::String,
                    NodeRole::Key,
                    node_flags::PURE_ASCII,
                );
                regs = r2;
                m = gap_next(m);
                p = val_p;
                handle_key_act!(act, (key_lo + u64::from(key_len) + 1) as usize, $on_skip, {
                    continue $val_lbl;
                });
            }
        };
    }

    // Whitespace skip respecting `NO_NL`: rejects `\n` in NDJSON fast mode without extra branches
    // in standard JSON mode (`NO_NL == false`).
    macro_rules! ws_indent {
        ($ptr:expr, $delta:expr) => {
            if NO_NL {
                match skip_ws_no_nl($ptr, end) {
                    Some(np) => np,
                    None => {
                        return (
                            regs,
                            Err(ParseError::new(
                                $ptr.offset_from(base) as usize,
                                ParseErrorKind::UnexpectedByte,
                            )),
                        );
                    }
                }
            } else {
                let (np, nind) = skip_ws_indent::<T, $delta>($ptr, end, ind);
                ind = nind;
                np
            }
        };
    }

    // Scans `"key" <ws> : <ws>`, updates `MemberGaps`, and dispatches key `SinkAction`.
    macro_rules! parse_key_and_colon {
        ($val_lbl:lifetime, $gap_start:expr, $parent_m_expr:expr, $on_skip:block) => {
            let key_start = p.add(1);
            let (np, nr, act, pure_key) =
                match scan_and_emit_string::<S, T>(p, base, end, sink, regs, NodeRole::Key) {
                    Ok(v) => v,
                    Err(e) => return (regs, Err(e)),
                };
            regs = nr;
            let key_end_off = np.offset_from(base) as usize;
            if act == SinkAction::Abort {
                return (
                    regs,
                    Err(ParseError::new(key_end_off, ParseErrorKind::SinkAborted)),
                );
            }
            if act == SinkAction::Stop {
                return (regs, Ok(key_end_off as u64));
            }
            let key_len = np.offset_from(key_start) as usize - 1;
            p = if let Some(vp) = colon_fast(np, end) {
                vp
            } else if NO_NL {
                match expect_colon_no_nl(np, base, end) {
                    Ok(vp) => vp,
                    Err(e) => return (regs, Err(e)),
                }
            } else {
                let after_colon = match expect_colon::<T>(np, base, end) {
                    Ok(after_colon) => after_colon,
                    Err(e) => return (regs, Err(e)),
                };
                skip_ws_after_colon::<T>(after_colon, end)
            };
            if m < GAP_TOTAL && !gaps.is_slot_dead(m) {
                let pm = $parent_m_expr;
                m = gaps.learn_or_retire(
                    m, pm, $gap_start, key_start, key_len, p, gap_base, gap_end, pure_key,
                );
            } else {
                m = gap_next(m);
            }
            handle_key_act!(act, key_end_off, $on_skip, {
                continue $val_lbl;
            });
        };
    }

    let nd_limit = if NO_NL && let Some(nd) = ndjson.as_deref() {
        nd.limit.unwrap_or(u64::MAX)
    } else {
        u64::MAX
    };

    // SAFETY: Every dereference below is guarded by `p < end`; `depth < INLINE_DEPTH` guards inline stack writes.
    unsafe {
        'val: loop {
            if p >= end {
                return (
                    regs,
                    Err(ParseError::new(src_len, ParseErrorKind::UnexpectedEof)),
                );
            }

            match *p {
                b'"' => {
                    let (np, nr, act, _) = match scan_and_emit_string::<S, T>(
                        p,
                        base,
                        end,
                        sink,
                        regs,
                        NodeRole::Value,
                    ) {
                        Ok(v) => v,
                        Err(e) => return (regs, Err(e)),
                    };
                    regs = nr;
                    handle_done_act!(act, np, true, ParseErrorKind::UnexpectedByte);
                    p = np;
                }

                b'-' | b'0'..=b'9' => {
                    let (np, r2, act) = match scan_and_emit_number(
                        p,
                        base,
                        end,
                        dk < 2 && opts.allow_trailing,
                        sink,
                        regs,
                    ) {
                        Ok(v) => v,
                        Err(e) => return (regs, Err(e)),
                    };
                    regs = r2;
                    handle_done_act!(act, np, false, ParseErrorKind::InvalidNumber);
                    p = np;
                    if !S::CAN_SKIP && !dk_is_obj(dk) && dk >= 2 {
                        // Tight run of comma-separated numbers inside an array (optional single
                        // space after `,`), flowing straight into `run_number_blocks` on `],[`.
                        while p < end && *p == b',' {
                            let mut np = p.add(1);
                            if np < end && *np == b' ' {
                                np = np.add(1);
                            }
                            if np < end && (*np == b'-' || (*np).wrapping_sub(b'0') < 10) {
                                let (np2, r3, act2) =
                                    match scan_and_emit_number(np, base, end, false, sink, regs) {
                                        Ok(v) => v,
                                        Err(e) => return (regs, Err(e)),
                                    };
                                regs = r3;
                                handle_done_act!(act2, np2, false, ParseErrorKind::InvalidNumber);
                                p = np2;
                                continue;
                            }
                            p = ws_indent!(np, INDENT_SAME);
                            continue 'val;
                        }
                        if dk_depth(dk) < INLINE_DEPTH
                            && end.offset_from(p) >= 64
                            && *p.add(2) == b'['
                            && *p == b']'
                            && *p.add(1) == b','
                        {
                            let nb_cap = fast_depth;
                            let (last, r2, stop_p, stop_kind, out_dep) = T::run_number_blocks::<S>(
                                p,
                                base,
                                end,
                                dk_depth(dk),
                                &mut stacks.stack[..nb_cap],
                                sink,
                                regs,
                            );
                            regs = r2;
                            if stop_kind != NumBlockStop::None {
                                return (
                                    regs,
                                    finish_numblocks_stop(
                                        stop_p,
                                        base,
                                        end,
                                        stop_kind,
                                        out_dep,
                                        opts.allow_trailing,
                                    ),
                                );
                            }
                            dk = pack_dk(out_dep, false);
                            if !last.is_null() {
                                if *last == b'[' {
                                    p = ws_indent!(last.add(1), INDENT_OPEN);
                                    if p >= end {
                                        return (
                                            regs,
                                            Err(ParseError::new(
                                                src_len,
                                                ParseErrorKind::UnexpectedEof,
                                            )),
                                        );
                                    }
                                    if *p == b']' {
                                        let d = dk_depth(dk) - 1;
                                        let parent_close = stacks.pop_close(d);
                                        dk = dk_from_parent(d, parent_close);
                                        let (r3, act) = sink.on_close(
                                            regs,
                                            p.offset_from(base) as u64,
                                            NodeKind::Array,
                                        );
                                        regs = r3;
                                        let np = p.add(1);
                                        handle_done_act!(
                                            act,
                                            np,
                                            true,
                                            ParseErrorKind::UnexpectedByte
                                        );
                                        p = np;
                                    } else {
                                        continue 'val;
                                    }
                                } else if *last == b']' {
                                    p = last.add(1);
                                } else {
                                    p = last;
                                }
                            }
                        }
                    }
                }

                b'{' => 'open_obj: {
                    let depth = dk_depth(dk);
                    let parent_m = m;
                    let parent_byte = dk_close_byte(dk);
                    if depth < fast_depth {
                        stacks.stack.get_unchecked_mut(depth).write(parent_byte);
                        stacks
                            .m_stack
                            .get_unchecked_mut(depth)
                            .write(parent_m as u16);
                    } else if let Err(e) = ParseStacks::push_ovf_vecs(
                        &mut stacks.stack_ovf,
                        Some((&mut stacks.m_stack_ovf, parent_m as u16)),
                        depth,
                        max_depth,
                        parent_byte,
                        p.offset_from(base) as usize,
                    ) {
                        return (regs, Err(e));
                    }
                    dk = pack_dk(depth + 1, true);
                    let (r2, act) = sink.on_open(
                        regs,
                        p.offset_from(base) as u64,
                        NodeKind::Object,
                        NodeRole::Value,
                    );
                    regs = r2;
                    handle_open_act!(act, NodeKind::Object, depth, true, {
                        break 'open_obj;
                    });
                    m = gaps.enter_object(parent_m);
                    p = p.add(1);
                    try_match_gap!('val, true, {
                        break 'open_obj;
                    });
                    let gap_start = p;
                    if p >= end {
                        return (
                            regs,
                            Err(ParseError::new(src_len, ParseErrorKind::UnexpectedEof)),
                        );
                    }
                    if *p != b'"' {
                        if *p <= b' ' {
                            p = ws_indent!(p, INDENT_OPEN);
                            if p >= end {
                                return (
                                    regs,
                                    Err(ParseError::new(src_len, ParseErrorKind::UnexpectedEof)),
                                );
                            }
                        }
                        if *p == b'}' {
                            let parent_close = stacks.pop_close(depth);
                            m = stacks.pop_m(depth);
                            dk = dk_from_parent(depth, parent_close);
                            let (r2, act) =
                                sink.on_close(regs, p.offset_from(base) as u64, NodeKind::Object);
                            regs = r2;
                            let np = p.add(1);
                            handle_done_act!(act, np, true, ParseErrorKind::UnexpectedByte);
                            p = np;
                            break 'open_obj;
                        } else if *p != b'"' {
                            return (
                                regs,
                                Err(ParseError::new(
                                    p.offset_from(base) as usize,
                                    ParseErrorKind::UnexpectedByte,
                                )),
                            );
                        }
                    }
                    parse_key_and_colon!('val, gap_start, parent_m, {});
                }

                b'[' => loop {
                    let mut depth = dk_depth(dk);
                    let parent_byte = dk_close_byte(dk);
                    if S::IS_NOOP && depth < fast_depth {
                        stacks.stack.get_unchecked_mut(depth).write(parent_byte);
                        depth += 1;
                        p = p.add(1);
                        if p < end && *p == b'[' && depth < fast_depth {
                            stacks.stack.get_unchecked_mut(depth).write(b']');
                            depth += 1;
                            p = p.add(1);
                            if p < end && *p == b'[' && depth < fast_depth {
                                let count = scan_and_fill_open_brackets(
                                    p,
                                    stacks.stack.as_mut_ptr().add(depth).cast::<u8>(),
                                    (fast_depth - depth).min(end.offset_from(p) as usize),
                                );
                                depth += count;
                                p = p.add(count);
                            }
                        }
                        dk = pack_dk(depth, false);
                    } else if !S::CAN_SKIP
                        && depth < fast_depth
                        && p.add(1) < end
                        && *p.add(1) == b'['
                    {
                        stacks.stack.get_unchecked_mut(depth).write(parent_byte);
                        let (np, ndk, nr, act) =
                            run_open_run::<S>(p, base, end, depth, fast_depth, stacks, sink, regs);
                        regs = nr;
                        dk = ndk;
                        p = np;
                        if act == SinkAction::Abort {
                            return (
                                regs,
                                Err(ParseError::new(
                                    p.offset_from(base) as usize,
                                    ParseErrorKind::SinkAborted,
                                )),
                            );
                        }
                        if act == SinkAction::Stop {
                            return (regs, Ok(p.offset_from(base) as u64));
                        }
                    } else {
                        if depth < fast_depth {
                            stacks.stack.get_unchecked_mut(depth).write(parent_byte);
                        } else if let Err(e) = ParseStacks::push_ovf_vecs(
                            &mut stacks.stack_ovf,
                            None,
                            depth,
                            max_depth,
                            parent_byte,
                            p.offset_from(base) as usize,
                        ) {
                            return (regs, Err(e));
                        }
                        dk = pack_dk(depth + 1, false);
                        let (r2, act) = sink.on_open(
                            regs,
                            p.offset_from(base) as u64,
                            NodeKind::Array,
                            NodeRole::Value,
                        );
                        regs = r2;
                        handle_open_act!(act, NodeKind::Array, depth, false, {
                            break;
                        });
                        p = p.add(1);
                    }
                    p = ws_indent!(p, INDENT_OPEN);
                    if p >= end {
                        return (
                            regs,
                            Err(ParseError::new(src_len, ParseErrorKind::UnexpectedEof)),
                        );
                    }
                    let nb = *p;
                    if nb == b'[' {
                        continue;
                    }
                    if nb == b']' {
                        let d = dk_depth(dk) - 1;
                        let parent_close = stacks.pop_close(d);
                        dk = dk_from_parent(d, parent_close);
                        let (r2, act) =
                            sink.on_close(regs, p.offset_from(base) as u64, NodeKind::Array);
                        regs = r2;
                        let np = p.add(1);
                        handle_done_act!(act, np, true, ParseErrorKind::UnexpectedByte);
                        p = np;
                        break;
                    }
                    continue 'val;
                },

                _ => {
                    let (np, kind) = match scan_literal_ptr(p, end) {
                        Ok(v) => v,
                        Err((ep, kind)) => {
                            return (
                                regs,
                                Err(ParseError::new(ep.offset_from(base) as usize, kind)),
                            );
                        }
                    };
                    if dk < 2
                        && opts.allow_trailing
                        && np < end
                        && !is_valid_value_follow(*np, 0, true, false)
                    {
                        return (
                            regs,
                            Err(ParseError::new(
                                np.offset_from(base) as usize,
                                ParseErrorKind::InvalidLiteral,
                            )),
                        );
                    }
                    let lo = p.offset_from(base) as u64;
                    let llen = np.offset_from(p) as u32;
                    let (r2, act) = sink.on_scalar(regs, lo, llen, kind, NodeRole::Value, 0);
                    regs = r2;
                    handle_done_act!(act, np, false, ParseErrorKind::InvalidLiteral);
                    p = np;
                }
            }

            // `'after`: register-only `dk` dispatch for `,`, `}`, `]` with tight close runs.
            loop {
                if S::CAN_SKIP && skip_rest {
                    skip_rest = false;
                    let out = skip_rest_of_containers::<S, T>(
                        p,
                        base,
                        end,
                        dk,
                        m,
                        max_depth,
                        opts.allow_trailing,
                        stacks,
                        sink,
                        regs,
                    );
                    p = out.p;
                    dk = out.dk;
                    m = out.m;
                    regs = out.regs;
                    if let Some(res) = out.early {
                        return (regs, res);
                    }
                }

                if dk < 2 {
                    if NO_NL && let Some(nd) = ndjson.as_deref_mut() {
                        let next_p = if p == end {
                            end
                        } else if *p == b'\n' {
                            p.add(1)
                        } else if *p == b'\r' && p.add(1) < end && *p.add(1) == b'\n' {
                            p.add(2)
                        } else {
                            return (regs, Ok(p.offset_from(gap_base) as u64));
                        };
                        let emitted = nd.emitted + 1;
                        nd.emitted = emitted;
                        let next_off = next_p.offset_from(gap_base) as usize;
                        nd.line_start = next_off;
                        if emitted >= nd_limit {
                            return (regs, Ok(u64::MAX));
                        }
                        if (emitted & (CANCEL_CHECK_INTERVAL - 1)) == 0 && nd.cancel.is_cancelled()
                        {
                            return (
                                regs,
                                Err(ParseError::new(next_off, ParseErrorKind::Cancelled)),
                            );
                        }
                        if next_p < end && *next_p == b'{' {
                            if S::IS_NOOP
                                && fast_depth > 0
                                && gap_slice.len() >= 128
                                && let Some(root_m) = gaps.root_live_slot()
                                && let Some((val_p, _, _)) = gaps.match_slot_validate::<T>(
                                    root_m,
                                    next_p.add(1),
                                    end,
                                    gap_base,
                                )
                            {
                                stacks.stack.get_unchecked_mut(0).write(0);
                                stacks.m_stack.get_unchecked_mut(0).write(GAP_TOTAL as u16);
                                dk = pack_dk(1, true);
                                m = gap_next(root_m);
                                p = val_p;
                                continue 'val;
                            }
                            p = next_p;
                            m = if gap_slice.len() >= 128 {
                                GAP_TOTAL
                            } else {
                                GAP_OFF
                            };
                            continue 'val;
                        }
                        return (regs, Ok(u64::MAX));
                    }
                    root_close = p.offset_from(base) as u64;
                    break 'val;
                }
                if dk_is_obj(dk) && m < GAP_TOTAL {
                    // Tight repeating-schema member loop: stays out of `'val`/`'after`
                    // across consecutive string, number, literal, and skipped fields.
                    // Specializes via `S::IS_NOOP` / `S::CAN_SKIP` at compile time.
                    loop {
                        let vb = if S::IS_NOOP {
                            let Some((val_p, vb, _)) =
                                gaps.match_slot_validate::<T>(m, p, end, gap_base)
                            else {
                                break;
                            };
                            m = gap_next(m);
                            p = val_p;
                            vb
                        } else {
                            let Some((val_p, vb, key_lo, key_len, _)) =
                                gaps.match_slot::<T>(m, p, base, end, gap_base, gap_end)
                            else {
                                break;
                            };
                            let (r2, act) = sink.on_scalar(
                                regs,
                                key_lo,
                                key_len,
                                NodeKind::String,
                                NodeRole::Key,
                                node_flags::PURE_ASCII,
                            );
                            regs = r2;
                            m = gap_next(m);
                            if act != SinkAction::Continue {
                                match act {
                                    SinkAction::Abort => {
                                        return (
                                            regs,
                                            Err(ParseError::new(
                                                (key_lo + u64::from(key_len) + 1) as usize,
                                                ParseErrorKind::SinkAborted,
                                            )),
                                        );
                                    }
                                    SinkAction::Stop => {
                                        return (regs, Ok(key_lo + u64::from(key_len) + 1));
                                    }
                                    SinkAction::SkipSubtree | SinkAction::SkipRestOfContainer
                                        if S::CAN_SKIP =>
                                    {
                                        p = match skip_scalar_or_value::<T>(
                                            val_p, base, end, dk, max_depth,
                                        ) {
                                            Ok(np) => np,
                                            Err(e) => return (regs, Err(e)),
                                        };
                                        if act == SinkAction::SkipRestOfContainer {
                                            skip_rest = true;
                                            break;
                                        }
                                        continue;
                                    }
                                    _ => {}
                                }
                            }
                            p = val_p;
                            vb
                        };
                        if vb == b'"' {
                            let (np, nr, vact, _) = match scan_and_emit_string::<S, T>(
                                p,
                                base,
                                end,
                                sink,
                                regs,
                                NodeRole::Value,
                            ) {
                                Ok(v) => v,
                                Err(e) => return (regs, Err(e)),
                            };
                            regs = nr;
                            if !S::IS_NOOP {
                                handle_done_act!(vact, np, true, ParseErrorKind::UnexpectedByte);
                            }
                            p = np;
                            if S::CAN_SKIP && skip_rest {
                                break;
                            }
                            continue;
                        }
                        if vb == b'-' || vb.wrapping_sub(b'0') < 10 {
                            let (np, r3, vact) =
                                match scan_and_emit_number(p, base, end, false, sink, regs) {
                                    Ok(v) => v,
                                    Err(e) => return (regs, Err(e)),
                                };
                            regs = r3;
                            if !S::IS_NOOP {
                                handle_done_act!(vact, np, false, ParseErrorKind::InvalidNumber);
                            }
                            p = np;
                            if S::CAN_SKIP && skip_rest {
                                break;
                            }
                            continue;
                        }
                        if vb == b't' || vb == b'f' || vb == b'n' {
                            let (np, kind) = match scan_literal_ptr(p, end) {
                                Ok(v) => v,
                                Err((ep, kind)) => {
                                    return (
                                        regs,
                                        Err(ParseError::new(ep.offset_from(base) as usize, kind)),
                                    );
                                }
                            };
                            if !S::IS_NOOP {
                                let lo = p.offset_from(base) as u64;
                                let llen = np.offset_from(p) as u32;
                                let (r3, vact) =
                                    sink.on_scalar(regs, lo, llen, kind, NodeRole::Value, 0);
                                regs = r3;
                                handle_done_act!(vact, np, false, ParseErrorKind::InvalidLiteral);
                            }
                            p = np;
                            if S::CAN_SKIP && skip_rest {
                                break;
                            }
                            continue;
                        }
                        continue 'val;
                    }
                    if S::CAN_SKIP && skip_rest {
                        continue;
                    }
                }
                if p >= end {
                    return (
                        regs,
                        Err(ParseError::new(src_len, ParseErrorKind::UnexpectedEof)),
                    );
                }
                let gap_start = p;
                let mut sep = *p;
                if sep <= b' ' {
                    p = ws_indent!(p, INDENT_CLOSE);
                    if p >= end {
                        return (
                            regs,
                            Err(ParseError::new(src_len, ParseErrorKind::UnexpectedEof)),
                        );
                    }
                    sep = *p;
                }

                if sep == b',' {
                    p = p.add(1);
                    if !dk_is_obj(dk) {
                        p = ws_indent!(p, INDENT_SAME);
                        continue 'val;
                    }
                    if p >= end {
                        return (
                            regs,
                            Err(ParseError::new(src_len, ParseErrorKind::UnexpectedEof)),
                        );
                    }
                    if !NO_NL && !S::CAN_SKIP && m >= GAP_TOTAL && *p == b'"' {
                        let (np, nm, nind, nr, exit) =
                            T::run_member_run::<S>(p, base, end, m, ind, sink, regs);
                        p = np;
                        m = nm;
                        ind = nind;
                        regs = nr;
                        match exit {
                            MemberRunExit::After => continue,
                            MemberRunExit::Value => continue 'val,
                            MemberRunExit::Stop(off) => return (regs, Ok(off)),
                            MemberRunExit::Err(e) => return (regs, Err(e)),
                        }
                    }
                    if *p != b'"' {
                        p = ws_indent!(p, INDENT_SAME);
                        if p >= end {
                            return (
                                regs,
                                Err(ParseError::new(src_len, ParseErrorKind::UnexpectedEof)),
                            );
                        }
                        if *p != b'"' {
                            return (
                                regs,
                                Err(ParseError::new(
                                    p.offset_from(base) as usize,
                                    ParseErrorKind::UnexpectedByte,
                                )),
                            );
                        }
                    }
                    parse_key_and_colon!('val, gap_start, stacks.peek_m(dk_depth(dk) - 1), {
                        continue;
                    });
                }

                let expect_close = dk_close_byte(dk);
                if sep == expect_close {
                    let mut depth = dk_depth(dk);
                    if depth <= INLINE_DEPTH {
                        // Emit consecutive closes inline (`}`, `}}`, `}]`, `]]`, ...) so
                        // `parse_core_body` avoids register spills on nested closes; only hand off
                        // `>= 8`-byte `]]]]]]]]` SWAR runs to `run_close_run`.
                        const ALL_CLOSE: u64 = 0x5D5D_5D5D_5D5D_5D5D;
                        let mut close_ch = expect_close;
                        loop {
                            let is_obj = is_obj_close(close_ch);
                            let kind = if is_obj {
                                NodeKind::Object
                            } else {
                                NodeKind::Array
                            };
                            let (r2, act) = sink.on_close(regs, p.offset_from(base) as u64, kind);
                            regs = r2;
                            depth -= 1;
                            p = p.add(1);
                            if is_obj {
                                m = usize::from(stacks.m_stack.get_unchecked(depth).assume_init());
                            }
                            close_ch = stacks.stack.get_unchecked(depth).assume_init();
                            dk = dk_from_parent(depth, close_ch);
                            if act != SinkAction::Continue {
                                handle_done_act!(act, p, true, ParseErrorKind::UnexpectedByte);
                                break;
                            }
                            if depth == 0 || p >= end || *p != close_ch {
                                break;
                            }
                            if close_ch == b']'
                                && depth >= 8
                                && end.offset_from(p) >= 8
                                && (p.cast::<u64>().read_unaligned() ^ ALL_CLOSE) == 0
                            {
                                if S::IS_NOOP {
                                    let run = count_close_brackets_noop(
                                        p,
                                        stacks.stack.as_ptr().cast::<u8>(),
                                        depth,
                                        end.offset_from(p) as usize,
                                    );
                                    p = p.add(run);
                                    depth -= run;
                                    dk = dk_from_parent(depth, b']');
                                    if depth == 0 || p >= end || *p != b']' {
                                        break;
                                    }
                                    continue;
                                }
                                let (np, ndk, nm, nr, act2) =
                                    run_close_run::<S>(p, base, end, dk, m, stacks, sink, regs);
                                regs = nr;
                                p = np;
                                dk = ndk;
                                m = nm;
                                handle_done_act!(act2, p, true, ParseErrorKind::UnexpectedByte);
                                break;
                            }
                        }
                    } else {
                        let (np, ndk, nm, nr, act) = run_close_overflow::<S>(
                            p,
                            base,
                            end,
                            dk,
                            m,
                            &stacks.stack,
                            &stacks.m_stack,
                            &mut stacks.stack_ovf,
                            &mut stacks.m_stack_ovf,
                            sink,
                            regs,
                        );
                        regs = nr;
                        p = np;
                        dk = ndk;
                        m = nm;
                        handle_done_act!(act, p, true, ParseErrorKind::UnexpectedByte);
                    }
                } else {
                    return (
                        regs,
                        Err(ParseError::new(
                            p.offset_from(base) as usize,
                            ParseErrorKind::UnexpectedByte,
                        )),
                    );
                }
            }
        }

        if !opts.allow_trailing {
            p = skip_ws::<T>(p, end);
            if p != end {
                return (
                    regs,
                    Err(ParseError::new(
                        p.offset_from(base) as usize,
                        ParseErrorKind::TrailingBytes,
                    )),
                );
            }
        }
        (regs, Ok(root_close))
    }
}

/// Object-safe bridge routing cold / zero-register [`DemandSink`]s through a single parser
/// monomorphization (`DynSinkAdapter`) while preserving `TapeSink`/`ValidateSink`/`ColumnarProjectSink`
/// specialization.
trait DynDemandSink {
    fn dyn_on_scalar(
        &mut self,
        lo: u64,
        len: u32,
        kind: NodeKind,
        role: NodeRole,
        flags: u16,
    ) -> SinkAction;
    fn dyn_on_open(&mut self, lo: u64, kind: NodeKind, role: NodeRole) -> SinkAction;
    fn dyn_on_close(&mut self, close_offset: u64, kind: NodeKind) -> SinkAction;
    fn dyn_open_array_run(&mut self, start_off: u64, count: usize) -> (SinkAction, usize);
    fn dyn_close_array_run(&mut self, start_off: u64, count: usize) -> (SinkAction, usize);
    fn dyn_close_inline_run(
        &mut self,
        step: &mut dyn FnMut() -> (u64, NodeKind, bool),
    ) -> SinkAction;
}

struct DynSinkWrapper<'a, S: DemandSink> {
    inner: &'a mut S,
    regs: S::Regs,
}

impl<S: DemandSink> DynDemandSink for DynSinkWrapper<'_, S> {
    #[inline]
    fn dyn_on_scalar(
        &mut self,
        lo: u64,
        len: u32,
        kind: NodeKind,
        role: NodeRole,
        flags: u16,
    ) -> SinkAction {
        let (r, act) = self.inner.on_scalar(self.regs, lo, len, kind, role, flags);
        self.regs = r;
        act
    }
    #[inline]
    fn dyn_on_open(&mut self, lo: u64, kind: NodeKind, role: NodeRole) -> SinkAction {
        let (r, act) = self.inner.on_open(self.regs, lo, kind, role);
        self.regs = r;
        act
    }
    #[inline]
    fn dyn_on_close(&mut self, close_offset: u64, kind: NodeKind) -> SinkAction {
        let (r, act) = self.inner.on_close(self.regs, close_offset, kind);
        self.regs = r;
        act
    }
    #[inline]
    fn dyn_open_array_run(&mut self, start_off: u64, count: usize) -> (SinkAction, usize) {
        let (r, act, n) = self.inner.open_array_run(self.regs, start_off, count);
        self.regs = r;
        (act, n)
    }
    #[inline]
    fn dyn_close_array_run(&mut self, start_off: u64, count: usize) -> (SinkAction, usize) {
        let (r, act, n) = self.inner.close_array_run(self.regs, start_off, count);
        self.regs = r;
        (act, n)
    }
    #[inline]
    fn dyn_close_inline_run(
        &mut self,
        step: &mut dyn FnMut() -> (u64, NodeKind, bool),
    ) -> SinkAction {
        let (r, act) = self.inner.close_inline_run(self.regs, step);
        self.regs = r;
        act
    }
}

struct DynSinkAdapter<'a>(&'a mut dyn DynDemandSink);

impl DemandSink for DynSinkAdapter<'_> {
    const IS_NOOP: bool = false;
    const CAN_SKIP: bool = true;
    type Regs = ();

    #[inline(always)]
    fn init_regs(&mut self) {}
    #[inline(always)]
    fn finish_regs(&mut self, _: ()) {}
    #[inline]
    fn on_scalar(
        &mut self,
        _: (),
        lo: u64,
        len: u32,
        kind: NodeKind,
        role: NodeRole,
        flags: u16,
    ) -> ((), SinkAction) {
        ((), self.0.dyn_on_scalar(lo, len, kind, role, flags))
    }
    #[inline]
    fn on_open(&mut self, _: (), lo: u64, kind: NodeKind, role: NodeRole) -> ((), SinkAction) {
        ((), self.0.dyn_on_open(lo, kind, role))
    }
    #[inline]
    fn on_close(&mut self, _: (), close_offset: u64, kind: NodeKind) -> ((), SinkAction) {
        ((), self.0.dyn_on_close(close_offset, kind))
    }
    #[inline]
    fn open_array_run(&mut self, _: (), start_off: u64, count: usize) -> ((), SinkAction, usize) {
        let (act, n) = self.0.dyn_open_array_run(start_off, count);
        ((), act, n)
    }
    #[inline]
    fn close_array_run(&mut self, _: (), start_off: u64, count: usize) -> ((), SinkAction, usize) {
        let (act, n) = self.0.dyn_close_array_run(start_off, count);
        ((), act, n)
    }
    #[inline]
    fn close_inline_run<F>(&mut self, _: (), mut step_close: F) -> ((), SinkAction)
    where
        F: FnMut() -> (u64, NodeKind, bool),
    {
        ((), self.0.dyn_close_inline_run(&mut step_close))
    }
}

#[inline(never)]
fn parse_dyn_with_gaps(
    gap_slice: &[u8],
    rec: core::ops::Range<usize>,
    gaps: &mut MemberGaps,
    sink: &mut dyn DynDemandSink,
    tier: IsaTier,
    opts: ParseOptions,
    cold: bool,
) -> Result<u64, ParseError> {
    let mut adapter = DynSinkAdapter(sink);
    if cold {
        dispatch_parser_tier_cold!(
            tier,
            parse_entry_with_gaps(gap_slice, rec.start, rec.end, gaps, &mut adapter, opts)
        )
    } else {
        dispatch_parser_tier!(
            tier,
            parse_entry_with_gaps(gap_slice, rec.start, rec.end, gaps, &mut adapter, opts)
        )
    }
}

#[inline]
fn run_dyn_sink<S: DemandSink>(
    gap_slice: &[u8],
    rec: core::ops::Range<usize>,
    gaps: &mut MemberGaps,
    sink: &mut S,
    tier: IsaTier,
    opts: ParseOptions,
    cold: bool,
) -> Result<u64, ParseError> {
    let regs = sink.init_regs();
    let mut wrap = DynSinkWrapper { inner: sink, regs };
    let res = parse_dyn_with_gaps(gap_slice, rec, gaps, &mut wrap, tier, opts, cold);
    wrap.inner.finish_regs(wrap.regs);
    res
}

/// Parses strict RFC 8259 JSON into `sink` using an explicit [`IsaTier`] and [`ParseOptions`].
///
/// Returns the byte offset immediately past the root value (or the early-stop offset when `sink`
/// returns [`SinkAction::Stop`]).
#[doc(hidden)]
#[inline]
pub fn parse_with_tier<S: DemandSink>(
    src: &[u8],
    sink: &mut S,
    tier: IsaTier,
    opts: ParseOptions,
) -> Result<u64, ParseError> {
    let mut gaps = MemberGaps::new();
    parse_with_gaps(src, 0, src.len(), &mut gaps, sink, tier, opts)
}

/// Cold-sink parser entry point routing through a single dynamic `DemandSink` parser copy and
/// capping x86-64 tiers at `X86V2Tier`.
#[inline]
pub(super) fn parse_with_options_cold<S: DemandSink>(
    src: &[u8],
    sink: &mut S,
    opts: ParseOptions,
) -> Result<u64, ParseError> {
    let mut gaps = MemberGaps::new();
    run_dyn_sink(
        src,
        0..src.len(),
        &mut gaps,
        sink,
        detect_tier(),
        opts,
        true,
    )
}

/// Parses strict RFC 8259 JSON into `sink` with custom [`ParseOptions`].
///
/// Returns the byte offset immediately past the root value (or the early-stop offset if `sink`
/// returns [`SinkAction::Stop`]).
#[inline]
pub fn parse_with_options<S: DemandSink>(
    src: &[u8],
    sink: &mut S,
    opts: ParseOptions,
) -> Result<u64, ParseError> {
    if !S::IS_NOOP && core::mem::size_of::<S::Regs>() == 0 {
        return parse_with_options_cold(src, sink, opts);
    }
    parse_with_tier(src, sink, detect_tier(), opts)
}

/// Parses strict RFC 8259 JSON into `sink` using default [`ParseOptions`].
///
/// Returns the byte offset immediately past the root value (or the early-stop offset if `sink`
/// returns [`SinkAction::Stop`]).
#[inline]
pub fn parse<S: DemandSink>(src: &[u8], sink: &mut S) -> Result<u64, ParseError> {
    parse_with_options(src, sink, ParseOptions::default())
}

/// Internal NDJSON / RFC 7464 entry reusing a chunk-scoped `MemberGaps` table across records.
/// Parses `&gap_slice[rec_lo..rec_hi]` while keeping `gap_slice`'s full read provenance.
#[inline]
pub(crate) fn parse_with_gaps<S: DemandSink>(
    gap_slice: &[u8],
    rec_lo: usize,
    rec_hi: usize,
    gaps: &mut MemberGaps,
    sink: &mut S,
    tier: IsaTier,
    opts: ParseOptions,
) -> Result<u64, ParseError> {
    if !S::IS_NOOP && core::mem::size_of::<S::Regs>() == 0 {
        return run_dyn_sink(gap_slice, rec_lo..rec_hi, gaps, sink, tier, opts, false);
    }
    dispatch_parser_tier!(
        tier,
        parse_entry_with_gaps(gap_slice, rec_lo, rec_hi, gaps, sink, opts)
    )
}

/// Internal chunk-level NDJSON validator dispatched once per chunk.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_ndjson_chunk(
    src: &[u8],
    range: core::ops::Range<usize>,
    file_offset_base: usize,
    gaps: &mut MemberGaps,
    tier: IsaTier,
    opts: ParseOptions,
    limit: Option<u64>,
    cancel: &dyn CancelToken,
) -> (u64, Option<ParseError>) {
    dispatch_parser_tier!(
        tier,
        validate_ndjson_chunk(src, range, file_offset_base, gaps, opts, limit, cancel)
    )
}

/// Validates strict RFC 8259 JSON using an explicit [`IsaTier`] and [`ParseOptions`].
#[doc(hidden)]
#[inline]
pub fn validate_with_tier(src: &[u8], tier: IsaTier, opts: ParseOptions) -> Result<(), ParseError> {
    let mut sink = ValidateSink;
    let _ = parse_with_tier(src, &mut sink, tier, opts)?;
    Ok(())
}

/// Validates strict RFC 8259 JSON without allocating a document, using custom [`ParseOptions`].
#[inline]
pub fn validate_with_options(src: &[u8], opts: ParseOptions) -> Result<(), ParseError> {
    validate_with_tier(src, detect_tier(), opts)
}

/// Validates strict RFC 8259 JSON without allocating a document.
#[inline]
pub fn validate(src: &[u8]) -> Result<(), ParseError> {
    validate_with_tier(src, detect_tier(), ParseOptions::default())
}

/// Parses strict RFC 8259 JSON into a [`TreeTape`] using an explicit [`IsaTier`] and [`ParseOptions`].
#[doc(hidden)]
#[inline]
pub fn build_with_tier(
    src: &[u8],
    tier: IsaTier,
    opts: ParseOptions,
) -> Result<TreeTape<'_>, ParseError> {
    let mut sink = TapeSink::new(src);
    match parse_with_tier(src, &mut sink, tier, opts) {
        Ok(root_close) => sink.finish(root_close),
        Err(e) if e.kind == ParseErrorKind::SinkAborted => match sink.failure_kind() {
            Some(kind) => Err(ParseError::from_u64(e.offset, kind)),
            None => Err(e),
        },
        Err(e) => Err(e),
    }
}

/// Parses strict RFC 8259 JSON into a zero-copy [`TreeTape`] using custom [`ParseOptions`].
#[inline]
pub fn build_with_options(src: &[u8], opts: ParseOptions) -> Result<TreeTape<'_>, ParseError> {
    build_with_tier(src, detect_tier(), opts)
}

/// Parses strict RFC 8259 JSON into a zero-copy [`TreeTape`].
#[inline]
pub fn build(src: &[u8]) -> Result<TreeTape<'_>, ParseError> {
    build_with_tier(src, detect_tier(), ParseOptions::default())
}

#[cfg(all(test, feature = "__columnar"))]
mod tests {
    use super::*;
    use crate::model::columnar::{
        ColSpec, ColumnVector, ColumnarProjectSink, ColumnarProjectState, Duplicates,
        NumericDriftMode, ProjectionPlan, ScalarValue, VectorBatch,
    };

    #[test]
    fn projected_early_stop_skips_tail_only_when_opted_in_and_strict_validates_every_byte() {
        let paths = [(&["a"][..], ColSpec::Int64), (&["b"][..], ColSpec::Int64)];
        let strict_first =
            ProjectionPlan::compile(&paths, Duplicates::First, NumericDriftMode::Sql3vl).unwrap();
        let relaxed_first = strict_first.clone().with_relaxed_early_stop(true);
        let relaxed_last =
            ProjectionPlan::compile(&paths, Duplicates::Last, NumericDriftMode::Sql3vl)
                .unwrap()
                .with_relaxed_early_stop(true);

        let run_one = |plan: &ProjectionPlan, rec: &[u8]| -> Result<(u64, i64, i64), ParseError> {
            let mut state = ColumnarProjectState::new(plan);
            let mut batch = VectorBatch {
                columns: plan
                    .schema()
                    .iter()
                    .map(|t| ColumnVector::new_empty(t.clone(), 1))
                    .collect(),
                sel: None,
                raw_len: 0,
                batch_seq: 0,
                batch_sub_seq: 0,
                outlier_mask: None,
                outlier_rows: None,
            };
            let mut sink =
                ColumnarProjectSink::new(plan, &mut batch, &mut state, rec, Some(rec), None, 0);
            let off = parse(rec, &mut sink)?;
            state.finish_batch(&mut batch, None).unwrap();
            let (ScalarValue::Int64(a), ScalarValue::Int64(b)) = (
                batch.columns[0].slice_row_typed_scalar(0),
                batch.columns[1].slice_row_typed_scalar(0),
            ) else {
                panic!("expected Int64 values");
            };
            Ok((off, a, b))
        };

        // Valid wide record: relaxed_first stops right after `"b":2` (at `,`), while strict scans all.
        let valid_wide = br#"{"a":1,"b":2,"c":"unused_tail_0000000000000000","d":[1,2,3]}"#;
        let (strict_off, sa, sb) = run_one(&strict_first, valid_wide).unwrap();
        let (relaxed_off, ra, rb) = run_one(&relaxed_first, valid_wide).unwrap();
        assert_eq!((sa, sb), (1, 2));
        assert_eq!((ra, rb), (1, 2));
        assert_eq!(strict_off as usize, valid_wide.len());
        assert_eq!(valid_wide[relaxed_off as usize], b',');

        // Corrupt tail after `"b":2`: strict RFC 8259 and Duplicates::Last MUST reject,
        // while opt-in relaxed_first skips the tail cleanly.
        let corrupt_tail = br#"{"a":1,"b":2,"c":INVALID_JSON}"#;
        assert!(run_one(&strict_first, corrupt_tail).is_err());
        assert!(run_one(&relaxed_last, corrupt_tail).is_err());
        let (off, a, b) = run_one(&relaxed_first, corrupt_tail).unwrap();
        assert_eq!((a, b), (1, 2));
        assert_eq!(corrupt_tail[off as usize], b',');

        // Corrupt token immediately glued to the stopped value MUST still be rejected even in relaxed mode!
        let glued_corrupt = br#"{"a":1,"b":2xyz,"c":3}"#;
        assert!(run_one(&relaxed_first, glued_corrupt).is_err());
    }

    #[test]
    #[should_panic(expected = "returned without consuming a close")]
    fn non_advancing_close_inline_run_sink_panics() {
        struct NonAdvancingSink;
        impl DemandSink for NonAdvancingSink {
            type Regs = ();
            fn init_regs(&mut self) {}
            fn finish_regs(&mut self, _: ()) {}
            fn on_scalar(
                &mut self,
                _: (),
                _: u64,
                _: u32,
                _: NodeKind,
                _: NodeRole,
                _: u16,
            ) -> ((), SinkAction) {
                ((), SinkAction::Continue)
            }
            fn on_open(&mut self, _: (), _: u64, _: NodeKind, _: NodeRole) -> ((), SinkAction) {
                ((), SinkAction::Continue)
            }
            fn on_close(&mut self, _: (), _: u64, _: NodeKind) -> ((), SinkAction) {
                ((), SinkAction::Continue)
            }
            fn close_inline_run<F>(&mut self, regs: (), _step_close: F) -> ((), SinkAction)
            where
                F: FnMut() -> (u64, NodeKind, bool),
            {
                (regs, SinkAction::Continue)
            }
        }

        let mut sink = NonAdvancingSink;
        let _ = parse(b"[[[[[[[[[[1]]]]]]]]]]", &mut sink);
    }

    #[test]
    fn deep_bracket_runs_validate_and_reject_boundaries() {
        use alloc::vec::Vec;
        for &d in &[
            1usize, 2, 3, 7, 8, 9, 15, 16, 17, 63, 64, 65, 66, 128, 257, 1023, 1024, 1025, 1040,
        ] {
            let mut buf = Vec::with_capacity(d * 2 + 16);
            buf.resize(d, b'[');
            buf.push(b'1');
            buf.resize(d * 2 + 1, b']');
            assert_eq!(validate(&buf), Ok(()), "plain depth {d}");
            assert!(build(&buf).is_ok(), "build depth {d}");

            // Object-wrapped deep array exercises `stack[1] == b'}'` at SIMD/SWAR/scalar boundaries.
            let mut wrapped = Vec::with_capacity(d * 2 + 16);
            wrapped.extend_from_slice(br#"{"a":"#);
            wrapped.extend_from_slice(&buf);
            wrapped.push(b'}');
            assert_eq!(validate(&wrapped), Ok(()), "wrapped depth {d}");

            // Mismatched final close, extra close, and truncated close must fail.
            let mut bad_close = wrapped.clone();
            bad_close[5 + d + 1 + d - 1] = b'}';
            assert!(validate(&bad_close).is_err(), "bad close depth {d}");
            let mut extra_close = buf.clone();
            extra_close.push(b']');
            assert!(validate(&extra_close).is_err(), "extra close depth {d}");
            assert!(
                validate(&buf[..buf.len() - 1]).is_err(),
                "truncated depth {d}"
            );
            // Strict `max_depth` enforcement right at boundary.
            let ok_opts = ParseOptions {
                max_depth: d,
                ..ParseOptions::default()
            };
            let fail_opts = ParseOptions {
                max_depth: d - 1,
                ..ParseOptions::default()
            };
            assert_eq!(validate_with_options(&buf, ok_opts), Ok(()));
            assert_eq!(
                validate_with_options(&buf, fail_opts).unwrap_err().kind,
                ParseErrorKind::DepthExceeded
            );
        }
    }
}
