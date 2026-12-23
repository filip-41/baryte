//! Leaf JSON whitespace, indent, string, and number scanners parameterized over `ParserTier`.

use crate::formats::json::common::{is_ws, non_digit_bytes, validate_escape_ptr};
use crate::formats::json::tier::ParserTier;
use crate::kern::json::{JsonKernel, Utf8Scan, scan_utf8_string_loop_scalar};
use crate::model::{
    DemandSink, MAX_SCALAR_LEN, NodeKind, NodeRole, ParseError, ParseErrorKind, SinkAction,
    node_flags,
};

/// 16-byte register-pair return (`x0, x1` on ARM64/x86-64 — zero stack SRET).
/// Bit 63 of `meta` = 0 -> ok (`ptr` = closing quote or end of number, `meta as u16` = `node_flags`);
/// Bit 63 of `meta` = 1 -> err (`ptr` = error pointer, `(meta & 0xFF)` = `ParseErrorKind`).
#[derive(Clone, Copy)]
#[repr(C)]
pub(super) struct ScanRes {
    pub(super) ptr: *const u8,
    meta: u64,
}

const ERR_BIT: u64 = 1u64 << 63;

impl ScanRes {
    #[inline(always)]
    pub(super) const fn ok(ptr: *const u8, flags: u16) -> Self {
        Self {
            ptr,
            meta: flags as u64,
        }
    }

    #[inline(always)]
    pub(super) const fn err(ptr: *const u8, kind: ParseErrorKind) -> Self {
        Self {
            ptr,
            meta: ERR_BIT | (kind as u64),
        }
    }

    #[inline(always)]
    pub(super) const fn is_err(self) -> bool {
        (self.meta & ERR_BIT) != 0
    }

    #[inline(always)]
    pub(super) const fn flags(self) -> u16 {
        self.meta as u16
    }

    #[cold]
    #[inline(never)]
    pub(super) unsafe fn into_err(self, base: *const u8) -> ParseError {
        let kind = ParseErrorKind::from_u8((self.meta & 0xFF) as u8)
            .unwrap_or(ParseErrorKind::NodeLimitExceeded);
        // SAFETY: `self.ptr` lies within `base..=end`.
        let offset = unsafe { self.ptr.offset_from(base) as usize };
        ParseError::new(offset, kind)
    }
}

/// Bit-packed indent predictor state: `(step: u32 << 32) | (cur: u24 << 8) | (ch: u8)`.
/// Passed and returned by value in a single GPR so LLVM never spills it to the stack.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(super) struct IndentState(u64);

impl IndentState {
    pub(super) const START: Self = Self(b' ' as u64);

    #[inline(always)]
    const fn cur(self) -> u64 {
        (self.0 >> 8) & 0x00FF_FFFF
    }

    #[inline(always)]
    const fn step(self) -> u64 {
        self.0 >> 32
    }

    #[inline(always)]
    const fn ch(self) -> u8 {
        self.0 as u8
    }

    #[inline(always)]
    const fn with_cur(self, cur: u64) -> Self {
        Self((self.0 & !0xFFFF_FF00) | ((cur & 0x00FF_FFFF) << 8))
    }

    #[inline(always)]
    const fn pack(step: u64, cur: u64, ch: u8) -> Self {
        Self(((step & 0xFFFF_FFFF) << 32) | ((cur & 0x00FF_FFFF) << 8) | (ch as u64))
    }

    /// Advances `cur` by one indent step on a matched opening-gap newline.
    #[inline(always)]
    pub(super) const fn advance_open(self) -> Self {
        self.with_cur(self.cur().wrapping_add(self.step()))
    }
}

pub(super) const INDENT_OPEN: i8 = 1;
pub(super) const INDENT_SAME: i8 = 0;
pub(super) const INDENT_CLOSE: i8 = -1;

#[inline(always)]
unsafe fn try_match_indent<T: ParserTier, const DELTA: i8>(
    line: *const u8,
    ind: IndentState,
) -> Option<(*const u8, IndentState)> {
    let cur = ind.cur();
    let step = ind.step();
    let k_u64 = if DELTA > 0 {
        cur.wrapping_add(step)
    } else if DELTA < 0 {
        cur.wrapping_sub(step)
    } else {
        cur
    };
    if k_u64 < 32 {
        let k = k_u64 as usize;
        // SAFETY: Caller guarantees `>= 32` readable bytes at `line` and `T`'s ISA tier is supported.
        unsafe {
            if T::Kernel::all_eq_byte_prefix(line, k, ind.ch()) && *line.add(k) > b' ' {
                let next_ind = if DELTA != 0 { ind.with_cur(k_u64) } else { ind };
                return Some((line.add(k), next_ind));
            }
        }
    }
    None
}

#[inline(always)]
pub(super) unsafe fn skip_ws_slow_impl<T: ParserTier>(
    mut p: *const u8,
    end: *const u8,
) -> *const u8 {
    // SAFETY: Caller guarantees `p <= end` in one readable allocation and `T`'s ISA tier is supported.
    unsafe {
        while end.offset_from(p) >= 16 {
            let k = T::Kernel::scan_non_ws_16(p);
            p = p.add(k);
            if k < 16 {
                return p;
            }
        }
        while p < end && is_ws(*p) {
            p = p.add(1);
        }
        p
    }
}

#[inline(always)]
pub(super) unsafe fn skip_ws<T: ParserTier>(p: *const u8, end: *const u8) -> *const u8 {
    // SAFETY: Caller guarantees `p <= end` and `T`'s ISA tier is supported.
    unsafe {
        if p < end && *p > b' ' {
            return p;
        }
        T::skip_ws_slow(p, end)
    }
}

/// Fast whitespace skip after `:` (handles compact `":"` with 0 extra ops and `": "` without a call).
#[inline(always)]
pub(super) unsafe fn skip_ws_after_colon<T: ParserTier>(p: *const u8, end: *const u8) -> *const u8 {
    // SAFETY: Caller guarantees `p <= end` and `T`'s ISA tier is supported.
    unsafe {
        if p < end {
            let b = *p;
            if b > b' ' {
                return p;
            }
            if b == b' ' && end.offset_from(p) > 1 && *p.add(1) > b' ' {
                return p.add(1);
            }
        }
        T::skip_ws_slow(p, end)
    }
}

/// Computes JSON string `node_flags` from escape and non-ASCII presence bits.
#[inline(always)]
pub(super) const fn string_flags(has_bs: bool, has_non_ascii: bool) -> u16 {
    (if has_bs { node_flags::NEEDS_DECODE } else { 0 })
        | (if !has_non_ascii {
            node_flags::PURE_ASCII
        } else {
            0
        })
}

/// Consumes optional whitespace and the required `:` separator after an object key.
#[inline(always)]
pub(super) unsafe fn expect_colon<T: ParserTier>(
    mut p: *const u8,
    base: *const u8,
    end: *const u8,
) -> Result<*const u8, ParseError> {
    // SAFETY: Caller guarantees `base <= p <= end` and `T`'s ISA tier is supported.
    unsafe {
        if p < end && *p == b':' {
            return Ok(p.add(1));
        }
        p = T::skip_ws_slow(p, end);
        if p >= end {
            return Err(ParseError::new(
                end.offset_from(base) as usize,
                ParseErrorKind::UnexpectedEof,
            ));
        }
        if *p != b':' {
            return Err(ParseError::new(
                p.offset_from(base) as usize,
                ParseErrorKind::UnexpectedByte,
            ));
        }
        Ok(p.add(1))
    }
}

/// Scans a JSON number at `p` (`*p` is `'-'` or `'0'..='9'`) and emits it to `sink`.
/// When `check_root_follow` is true (root scalar with `allow_trailing`), validates the follow byte
/// before emitting so an invalid token like `123abc` reports `InvalidNumber` without hitting `sink`.
#[inline(always)]
pub(super) unsafe fn scan_and_emit_number<S: DemandSink>(
    p: *const u8,
    base: *const u8,
    end: *const u8,
    check_root_follow: bool,
    sink: &mut S,
    regs: S::Regs,
) -> Result<(*const u8, S::Regs, SinkAction), ParseError> {
    // SAFETY: Caller guarantees `base <= p < end` and `*p` is `'-'` or `'0'..='9'`.
    unsafe {
        let nr = scan_number_ptr(p, end);
        if nr.is_err() {
            return Err(nr.into_err(base));
        }
        let lo = p.offset_from(base) as usize;
        let nlen = nr.ptr.offset_from(p) as usize;
        if nlen > MAX_SCALAR_LEN {
            return Err(ParseError::new(lo, ParseErrorKind::NodeLimitExceeded));
        }
        if check_root_follow
            && nr.ptr < end
            && !crate::formats::json::common::is_valid_value_follow(*nr.ptr, 0, true, false)
        {
            return Err(ParseError::new(
                nr.ptr.offset_from(base) as usize,
                ParseErrorKind::InvalidNumber,
            ));
        }
        let (regs, act) = sink.on_scalar(
            regs,
            lo as u64,
            nlen as u32,
            NodeKind::Number,
            NodeRole::Value,
            nr.flags(),
        );
        Ok((nr.ptr, regs, act))
    }
}

/// Out-of-line indent learner & whitespace fallback (only runs when prediction misses or `< 33` B left).
#[inline(always)]
pub(super) unsafe fn skip_ws_indent_learn_impl<T: ParserTier, const DELTA: i8>(
    p: *const u8,
    end: *const u8,
    mut ind: IndentState,
) -> (*const u8, IndentState) {
    // SAFETY: Caller guarantees `p <= end` in one readable allocation and `T`'s ISA tier is supported.
    unsafe {
        let room = end.offset_from(p);
        let line = if room > 32 && *p == b'\n' {
            p.add(1)
        } else if room > 33 && *p == b'\r' && *p.add(1) == b'\n' {
            let l = p.add(2);
            if let Some(hit) = try_match_indent::<T, DELTA>(l, ind) {
                return hit;
            }
            l
        } else {
            core::ptr::null()
        };

        let q = skip_ws_slow_impl::<T>(p, end);

        if !line.is_null() {
            let n = q.offset_from(line) as u64;
            let step = if DELTA > 0 {
                n.wrapping_sub(ind.cur())
            } else {
                ind.step()
            };
            let ch = if n == 0 { ind.ch() } else { *line };
            ind = IndentState::pack(step, n, ch);
        }
        (q, ind)
    }
}

/// Compact-first whitespace + predicted-indent skip.
#[inline(always)]
pub(super) unsafe fn skip_ws_indent<T: ParserTier, const DELTA: i8>(
    p: *const u8,
    end: *const u8,
    ind: IndentState,
) -> (*const u8, IndentState) {
    // SAFETY: Caller guarantees `p <= end` in one readable allocation and `T`'s ISA tier is supported.
    unsafe {
        if p < end {
            let c = *p;
            if c > b' ' {
                return (p, ind);
            }
            if c == b'\n' && end.offset_from(p) > 32 {
                if let Some(hit) = try_match_indent::<T, DELTA>(p.add(1), ind) {
                    return hit;
                }
            } else if c == b' ' && end.offset_from(p) > 1 && *p.add(1) > b' ' {
                return (p.add(1), ind);
            }
        }
        T::skip_ws_indent_learn::<DELTA>(p, end, ind)
    }
}

/// Lookup table marking JSON string stop bytes (`< 0x20`, `'"'`, `'\\'`, `>= 0x80`).
#[cfg(target_arch = "aarch64")]
static STRING_STOP_LUT: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 0usize;
    while i < 0x20 {
        t[i] = 1;
        i += 1;
    }
    t[b'"' as usize] = 1;
    t[b'\\' as usize] = 1;
    let mut j = 0x80usize;
    while j < 256 {
        t[j] = 1;
        j += 1;
    }
    t
};

/// Cold branch hint on stable Rust so LLVM emits straight-line fallthrough (`cbnz` to out-of-line
/// exit) instead of consecutive taken `cbz` branches across unrolled key-byte probes.
#[cfg(target_arch = "aarch64")]
#[cold]
#[inline(always)]
fn cold_key_stop() {}

/// Unrolled byte-table probe for short ASCII object keys in `run_member_run` on ARM64
/// (pipelined out-of-order with zero SWAR `rbit`/`clz` latency chain on wide objects).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn scan_key_probe_32(start: *const u8) -> usize {
    // SAFETY: Caller guarantees 32 readable bytes at `start`.
    unsafe {
        let lut = STRING_STOP_LUT.as_ptr();
        let mut i = 0usize;
        while i < 32 {
            if *lut.add(usize::from(*start.add(i))) != 0 {
                cold_key_stop();
                return i;
            }
            if *lut.add(usize::from(*start.add(i + 1))) != 0 {
                cold_key_stop();
                return i + 1;
            }
            if *lut.add(usize::from(*start.add(i + 2))) != 0 {
                cold_key_stop();
                return i + 2;
            }
            if *lut.add(usize::from(*start.add(i + 3))) != 0 {
                cold_key_stop();
                return i + 3;
            }
            i += 4;
        }
        32
    }
}

/// Scans and emits a short ASCII object key using the unrolled byte probe on ARM64 (used inside
/// `run_member_run` for wide/non-repeating objects), delegating to `scan_and_emit_string` elsewhere.
#[inline(always)]
pub(super) unsafe fn scan_and_emit_member_key<S: DemandSink, T: ParserTier>(
    quote_p: *const u8,
    base: *const u8,
    end: *const u8,
    sink: &mut S,
    regs: S::Regs,
) -> Result<(*const u8, S::Regs, SinkAction), ParseError> {
    // SAFETY: Caller guarantees `base <= quote_p < end` and `*quote_p == b'"'`.
    unsafe {
        #[cfg(target_arch = "aarch64")]
        {
            let start = quote_p.add(1);
            if end.offset_from(start) >= 32 {
                let k = scan_key_probe_32(start);
                let q = start.add(k);
                if k < 32 && *q == b'"' {
                    let lo = start.offset_from(base) as u64;
                    let (regs, act) = sink.on_scalar(
                        regs,
                        lo,
                        k as u32,
                        NodeKind::String,
                        NodeRole::Key,
                        node_flags::PURE_ASCII,
                    );
                    return Ok((q.add(1), regs, act));
                }
            }
        }
        let (np, regs, act, _) =
            scan_and_emit_string::<S, T>(quote_p, base, end, sink, regs, NodeRole::Key)?;
        Ok((np, regs, act))
    }
}

/// Scans and emits a JSON string starting at `quote_p` (`*quote_p == b'"'`).
/// Fast path handles `< 16`-byte (and `<= 32`-byte Value) pure-ASCII strings with zero
/// out-of-line calls and never re-scans bytes `16..32`. Returns `(next_ptr, regs, action, pure_ascii_raw)`.
#[inline(always)]
pub(super) unsafe fn scan_and_emit_string<S: DemandSink, T: ParserTier>(
    quote_p: *const u8,
    base: *const u8,
    end: *const u8,
    sink: &mut S,
    regs: S::Regs,
    role: NodeRole,
) -> Result<(*const u8, S::Regs, SinkAction, bool), ParseError> {
    // SAFETY: Caller guarantees `base <= quote_p < end` in one readable allocation and `T`'s ISA tier is supported.
    unsafe {
        let start = quote_p.add(1);
        let sr = if end.offset_from(start) >= 16 {
            let k = T::Kernel::scan_string_16(start);
            let q = start.add(k);
            if k < 16 {
                let stop_b = *q;
                if stop_b == b'"' {
                    let lo = start.offset_from(base) as u64;
                    let (regs, act) = sink.on_scalar(
                        regs,
                        lo,
                        k as u32,
                        NodeKind::String,
                        role,
                        node_flags::PURE_ASCII,
                    );
                    return Ok((q.add(1), regs, act, true));
                }
                if stop_b == b'\\' {
                    if role == NodeRole::Key {
                        scan_string_tail(q, end)
                    } else {
                        T::scan_string_escaped(q, end)
                    }
                } else {
                    T::scan_string_utf8(q, end)
                }
            } else if role == NodeRole::Value && end.offset_from(q) >= 16 {
                let k2 = T::Kernel::scan_string_16(q);
                let q2 = q.add(k2);
                if k2 < 16 {
                    let stop_b = *q2;
                    if stop_b == b'"' {
                        let lo = start.offset_from(base) as u64;
                        let (regs, act) = sink.on_scalar(
                            regs,
                            lo,
                            (16 + k2) as u32,
                            NodeKind::String,
                            role,
                            node_flags::PURE_ASCII,
                        );
                        return Ok((q2.add(1), regs, act, true));
                    }
                    if stop_b == b'\\' {
                        T::scan_string_escaped(q2, end)
                    } else {
                        T::scan_string_utf8(q2, end)
                    }
                } else {
                    T::scan_string_long(start, q2, end)
                }
            } else {
                T::scan_string_long(start, q, end)
            }
        } else {
            scan_string_tail(start, end)
        };

        if sr.is_err() {
            return Err(sr.into_err(base));
        }
        let lo = start.offset_from(base) as usize;
        let slen_usize = sr.ptr.offset_from(start) as usize;
        if slen_usize > MAX_SCALAR_LEN {
            return Err(ParseError::new(lo, ParseErrorKind::NodeLimitExceeded));
        }
        let flags = sr.flags();
        let (regs, act) = sink.on_scalar(
            regs,
            lo as u64,
            slen_usize as u32,
            NodeKind::String,
            role,
            flags,
        );
        let pure_raw =
            (flags & (node_flags::PURE_ASCII | node_flags::NEEDS_DECODE)) == node_flags::PURE_ASCII;
        Ok((sr.ptr.add(1), regs, act, pure_raw))
    }
}

#[inline(always)]
pub(super) unsafe fn dispatch_string_stop<T: ParserTier>(p: *const u8, end: *const u8) -> ScanRes {
    // SAFETY: Caller guarantees `p < end` and `T`'s ISA tier is supported.
    unsafe {
        let b = *p;
        if b == b'"' {
            return ScanRes::ok(p, node_flags::PURE_ASCII);
        }
        if b == b'\\' {
            return T::scan_string_escaped(p, end);
        }
        T::scan_string_utf8(p, end)
    }
}

#[inline(always)]
const fn is_string_stop(b: u8) -> bool {
    b == b'"' || b == b'\\' || b < 0x20 || b >= 0x80
}

#[inline(always)]
pub(super) unsafe fn scan_string_long_impl<T: ParserTier>(
    start: *const u8,
    mut p: *const u8,
    end: *const u8,
) -> ScanRes {
    // SAFETY: Caller guarantees `p == start + 16` or `p == start + 32` after pure-ASCII 16 B
    // probes, `p <= end`, and `T`'s ISA tier is supported.
    unsafe {
        let adv = p.offset_from(start) as usize;
        debug_assert!(adv == 16 || adv == 32);

        // Second 16 B probe when caller only probed bytes `0..16` (Keys, skipper, or `< 32` B left).
        if adv == 16 && end.offset_from(p) >= 16 {
            let k = T::Kernel::scan_string_16(p);
            p = p.add(k);
            if k < 16 {
                return dispatch_string_stop::<T>(p, end);
            }
        }

        p = T::Kernel::scan_ascii_string_64_loop(p, end);
        if p < end && is_string_stop(*p) {
            return dispatch_string_stop::<T>(p, end);
        }
        while end.offset_from(p) >= 16 {
            let k = T::Kernel::scan_string_16(p);
            p = p.add(k);
            if k < 16 {
                break;
            }
        }
        if p < end {
            if is_string_stop(*p) {
                return dispatch_string_stop::<T>(p, end);
            }
            return scan_string_tail(p, end);
        }
        ScanRes::err(end, ParseErrorKind::UnexpectedEof)
    }
}

#[inline(always)]
pub(super) unsafe fn scan_string_escaped_impl<T: ParserTier>(
    mut p: *const u8,
    end: *const u8,
) -> ScanRes {
    let mut has_non_ascii = false;
    // SAFETY: All pointer arithmetic is bounded against `end` and `T`'s ISA tier is supported.
    unsafe {
        if end.offset_from(p) >= 64 {
            let r = T::Kernel::scan_escaped_string_64(p, end);
            has_non_ascii |= r.has_non_ascii;
            if r.closed {
                return ScanRes::ok(r.ptr, string_flags(true, has_non_ascii));
            }
            p = r.ptr;
        }
        loop {
            while p < end && *p == b'\\' {
                match validate_escape_ptr(p, end) {
                    Ok((np, esc_non_ascii)) => {
                        has_non_ascii |= esc_non_ascii;
                        p = np;
                    }
                    Err((ep, kind)) => return ScanRes::err(ep, kind),
                }
            }

            if end.offset_from(p) >= 16 {
                let k = T::Kernel::scan_string_16(p);
                p = p.add(k);
                if k == 16 {
                    p = T::Kernel::scan_ascii_string_64_loop(p, end);
                    while end.offset_from(p) >= 16 {
                        let k2 = T::Kernel::scan_string_16(p);
                        p = p.add(k2);
                        if k2 < 16 {
                            break;
                        }
                    }
                }
            }
            if p >= end {
                return ScanRes::err(end, ParseErrorKind::UnexpectedEof);
            }
            let b = *p;
            if b == b'"' {
                return ScanRes::ok(p, string_flags(true, has_non_ascii));
            }
            if b == b'\\' {
                continue;
            }
            if b < 0x20 {
                return ScanRes::err(p, ParseErrorKind::InvalidControlChar);
            }
            if b >= 0x80 {
                has_non_ascii = true;
                match T::Kernel::scan_utf8_string_loop(p, end, true) {
                    Utf8Scan::Stop { ptr: np, .. } => p = np,
                    Utf8Scan::Truncated => return ScanRes::err(end, ParseErrorKind::UnexpectedEof),
                    Utf8Scan::Invalid(bad_p) => {
                        return ScanRes::err(bad_p, ParseErrorKind::InvalidUtf8);
                    }
                }
                continue;
            }
            p = p.add(1);
        }
    }
}

#[inline(always)]
pub(super) unsafe fn scan_string_utf8_impl<T: ParserTier>(
    mut p: *const u8,
    end: *const u8,
) -> ScanRes {
    let mut has_bs = false;
    let mut has_non_ascii = false;
    let mut try_short = true;
    // SAFETY: All pointer reads are guarded by `p < end` and `T`'s ISA tier is supported.
    unsafe {
        while p < end {
            let b = *p;
            if b == b'"' {
                return ScanRes::ok(p, string_flags(has_bs, has_non_ascii));
            }
            if b < 0x20 {
                return ScanRes::err(p, ParseErrorKind::InvalidControlChar);
            }
            if b == b'\\' {
                has_bs = true;
                match validate_escape_ptr(p, end) {
                    Ok((np, esc_non_ascii)) => {
                        has_non_ascii |= esc_non_ascii;
                        p = np;
                    }
                    Err((ep, kind)) => return ScanRes::err(ep, kind),
                }
                continue;
            }
            match T::Kernel::scan_utf8_string_loop(p, end, try_short) {
                Utf8Scan::Stop {
                    ptr: np,
                    saw_non_ascii,
                } => {
                    if np.offset_from(p) >= 32 {
                        try_short = false;
                    }
                    has_non_ascii |= saw_non_ascii;
                    p = np;
                }
                Utf8Scan::Truncated => return ScanRes::err(end, ParseErrorKind::UnexpectedEof),
                Utf8Scan::Invalid(bad_p) => {
                    return ScanRes::err(bad_p, ParseErrorKind::InvalidUtf8);
                }
            }
        }
        ScanRes::err(end, ParseErrorKind::UnexpectedEof)
    }
}

/// Non-generic cold tail scanner for `< 16 B` remaining bytes (uses scalar UTF-8 directly without
/// per-tier duplication or 64 B SIMD tail setup).
#[cold]
#[inline(never)]
pub(super) unsafe fn scan_string_tail(mut p: *const u8, end: *const u8) -> ScanRes {
    let mut has_bs = false;
    let mut has_non_ascii = false;
    // SAFETY: All pointer reads are guarded by `p < end`.
    unsafe {
        while p < end {
            let b = *p;
            if b == b'"' {
                return ScanRes::ok(p, string_flags(has_bs, has_non_ascii));
            }
            if b == b'\\' {
                has_bs = true;
                match validate_escape_ptr(p, end) {
                    Ok((np, esc_non_ascii)) => {
                        has_non_ascii |= esc_non_ascii;
                        p = np;
                    }
                    Err((ep, kind)) => return ScanRes::err(ep, kind),
                }
                continue;
            }
            if b < 0x20 {
                return ScanRes::err(p, ParseErrorKind::InvalidControlChar);
            }
            if b >= 0x80 {
                has_non_ascii = true;
                match scan_utf8_string_loop_scalar(p, end) {
                    Utf8Scan::Stop { ptr: np, .. } => p = np,
                    Utf8Scan::Truncated => return ScanRes::err(end, ParseErrorKind::UnexpectedEof),
                    Utf8Scan::Invalid(bad_p) => {
                        return ScanRes::err(bad_p, ParseErrorKind::InvalidUtf8);
                    }
                }
                continue;
            }
            p = p.add(1);
        }
        ScanRes::err(end, ParseErrorKind::UnexpectedEof)
    }
}

#[inline(always)]
unsafe fn scan_digits_swar(mut p: *const u8, end: *const u8) -> *const u8 {
    // SAFETY: Caller guarantees `p <= end` in one readable allocation.
    unsafe {
        while end.offset_from(p) >= 8 {
            let nd = non_digit_bytes(p.cast::<u64>().read_unaligned());
            if nd != 0 {
                return p.add((nd.trailing_zeros() >> 3) as usize);
            }
            p = p.add(8);
        }
        while p < end && (*p).wrapping_sub(b'0') < 10 {
            p = p.add(1);
        }
        p
    }
}

#[inline(always)]
pub(super) unsafe fn scan_number_ptr(start: *const u8, end: *const u8) -> ScanRes {
    // SAFETY: Caller guarantees `start < end` and `*start` is `'-'` or `'0'..='9'`.
    unsafe {
        let mut p = start;
        if *p == b'-' {
            p = p.add(1);
            if p >= end {
                return ScanRes::err(end, ParseErrorKind::UnexpectedEof);
            }
        }
        let int_start = p;
        let first = *p;
        if first == b'0' {
            p = p.add(1);
            if p < end && (*p).wrapping_sub(b'0') < 10 {
                return ScanRes::err(p, ParseErrorKind::InvalidNumber);
            }
        } else if first.wrapping_sub(b'0') < 10 {
            p = scan_digits_swar(p.add(1), end);
        } else {
            return ScanRes::err(p, ParseErrorKind::InvalidNumber);
        }
        let int_digits = p.offset_from(int_start) as usize;

        let mut has_frac_or_exp = false;
        if p < end && *p == b'.' {
            has_frac_or_exp = true;
            p = p.add(1);
            if p >= end {
                return ScanRes::err(end, ParseErrorKind::UnexpectedEof);
            }
            let frac_start = p;
            p = scan_digits_swar(p, end);
            if p == frac_start {
                return ScanRes::err(frac_start, ParseErrorKind::InvalidNumber);
            }
        }
        if p < end && ((*p | 0x20) == b'e') {
            has_frac_or_exp = true;
            p = p.add(1);
            if p < end && (*p == b'+' || *p == b'-') {
                p = p.add(1);
            }
            if p >= end {
                return ScanRes::err(end, ParseErrorKind::UnexpectedEof);
            }
            let exp_start = p;
            p = scan_digits_swar(p, end);
            if p == exp_start {
                return ScanRes::err(exp_start, ParseErrorKind::InvalidNumber);
            }
        }

        let flags = if has_frac_or_exp {
            node_flags::HAS_FRAC_OR_EXP
        } else if int_digits <= 18 {
            node_flags::INT_FAST
        } else {
            0
        };
        ScanRes::ok(p, flags)
    }
}
