//! Boundary-straddling string/scalar validation and giant-number DFA for parallel JSON parsing.

use crate::formats::json::common::{is_ws, scan_literal_ptr, validate_escape_ptr};
use crate::formats::json::scan::scan_number_ptr;
use crate::kern::json::{BlockMasks, Utf8Char, validate_utf8_char_scalar};
use crate::model::{NodeKind, ParseError, ParseErrorKind, decode_hex4_bytes, node_flags};

use super::ChunkPlan;

pub(super) const STR_FLAG_HAS_BS: u8 = 1 << 0;
pub(super) const STR_FLAG_HAS_NON_ASCII: u8 = 1 << 1;

#[inline(always)]
pub(super) const fn pack_str_flags(has_bs: bool, has_non_ascii: bool) -> u8 {
    (if has_bs { STR_FLAG_HAS_BS } else { 0 })
        | (if has_non_ascii {
            STR_FLAG_HAS_NON_ASCII
        } else {
            0
        })
}

#[inline(always)]
pub(super) const fn node_flags_from_str_bits(bits: u8) -> u16 {
    (if (bits & STR_FLAG_HAS_BS) != 0 {
        node_flags::NEEDS_DECODE
    } else {
        0
    }) | (if (bits & STR_FLAG_HAS_NON_ASCII) == 0 {
        node_flags::PURE_ASCII
    } else {
        0
    })
}

/// Returns `true` iff `b` is neither JSON whitespace nor a structural delimiter/quote.
#[inline(always)]
pub(super) const fn is_scalar_byte_outside(b: u8) -> bool {
    !is_ws(b) && !matches!(b, b'{' | b'}' | b'[' | b']' | b':' | b',' | b'"')
}

/// Scans an unquoted JSON scalar (number or `true`/`false`/`null`) starting at `src[start]`.
#[inline(always)]
pub(super) fn scan_unquoted_scalar_at(
    src: &[u8],
    start: usize,
) -> Result<(usize, NodeKind, u16), ParseError> {
    match src[start] {
        b'-' | b'0'..=b'9' => {
            scan_number_at(src, start).map(|(end, fl)| (end, NodeKind::Number, fl))
        }
        b't' | b'f' | b'n' => scan_literal_at(src, start).map(|(end, k)| (end, k, 0)),
        _ => Err(ParseError::new(start, ParseErrorKind::UnexpectedByte)),
    }
}

/// Scans an RFC 8259 number starting at `src[start]`.
#[inline(always)]
pub(super) fn scan_number_at(src: &[u8], start: usize) -> Result<(usize, u16), ParseError> {
    let base = src.as_ptr();
    // SAFETY: `start < src.len()` checked by callers; `end` is one past `src`.
    unsafe {
        let nr = scan_number_ptr(base.add(start), base.add(src.len()));
        if nr.is_err() {
            return Err(nr.into_err(base));
        }
        Ok((nr.ptr.offset_from(base) as usize, nr.flags()))
    }
}

/// Scans `true`, `false`, or `null` at `src[start]`.
#[inline(always)]
pub(super) fn scan_literal_at(src: &[u8], start: usize) -> Result<(usize, NodeKind), ParseError> {
    let base = src.as_ptr();
    // SAFETY: `start < src.len()` checked by callers; `end` is one past `src`.
    unsafe {
        match scan_literal_ptr(base.add(start), base.add(src.len())) {
            Ok((np, kind)) => Ok((np.offset_from(base) as usize, kind)),
            Err((ep, kind)) => Err(ParseError::new(ep.offset_from(base) as usize, kind)),
        }
    }
}

#[inline(always)]
fn validate_escape_at(src: &[u8], pos: usize) -> Result<(usize, bool), ParseError> {
    let base = src.as_ptr();
    // SAFETY: `pos < src.len()`; `end` is one past `src`.
    unsafe {
        match validate_escape_ptr(base.add(pos), base.add(src.len())) {
            Ok((np, na)) => Ok((np.offset_from(base) as usize, na)),
            Err((ep, kind)) => Err(ParseError::new(ep.offset_from(base) as usize, kind)),
        }
    }
}

#[inline(always)]
fn validate_utf8_char_at(src: &[u8], pos: usize) -> Result<usize, ParseError> {
    let base = src.as_ptr();
    // SAFETY: `pos < src.len()`; `end` is one past `src`.
    match unsafe { validate_utf8_char_scalar(base.add(pos), base.add(src.len())) } {
        Utf8Char::Ok(step) => Ok(pos + step),
        Utf8Char::Truncated => Err(ParseError::new(src.len(), ParseErrorKind::UnexpectedEof)),
        Utf8Char::Invalid => Err(ParseError::new(pos, ParseErrorKind::InvalidUtf8)),
    }
}

#[inline]
fn is_byte_escaped(
    src: &[u8],
    plans: &[ChunkPlan],
    prev_wave_last_plan: Option<ChunkPlan>,
    p: usize,
    mut c_p: usize,
) -> bool {
    while c_p > 0 && p < plans[c_p].start {
        c_p -= 1;
    }
    let (chunk_start, esc_in) = if p < plans[c_p].start {
        let prev = prev_wave_last_plan.expect("p < wave start requires prev wave plan");
        debug_assert!(p >= prev.start);
        (prev.start, prev.esc_in)
    } else {
        (plans[c_p].start, plans[c_p].esc_in)
    };
    let mut q = p;
    while q > chunk_start && src[q - 1] == b'\\' {
        q -= 1;
    }
    let parity = ((p - q) & 1) as u8;
    if q == chunk_start {
        (parity ^ esc_in) != 0
    } else {
        parity != 0
    }
}

#[inline]
fn is_unescaped_high_surrogate_at(
    src: &[u8],
    plans: &[ChunkPlan],
    prev_wave_last_plan: Option<ChunkPlan>,
    p: usize,
    open_q: usize,
    c_hint: usize,
) -> bool {
    p > open_q
        && p + 6 <= src.len()
        && src[p] == b'\\'
        && src[p + 1] == b'u'
        && !is_byte_escaped(src, plans, prev_wave_last_plan, p, c_hint)
        && matches!(
            decode_hex4_bytes(src[p + 2], src[p + 3], src[p + 4], src[p + 5]),
            Some(0xD800..=0xDBFF)
        )
}

/// Computes exact resume offset `>= s_c` inside chunk `c` for a straddling string, skipping
/// continuation bytes of any escape or UTF-8 sequence owned by chunk `c - 1`.
pub(super) fn find_str_chunk_resume(
    src: &[u8],
    plans: &[ChunkPlan],
    prev_wave_last_plan: Option<ChunkPlan>,
    c: usize,
    seg_end: usize,
) -> usize {
    let (s_c, open_q) = (plans[c].start, plans[c].prev_quote_before);
    if s_c >= seg_end || open_q == usize::MAX {
        return s_c;
    }

    // Check high surrogates before `esc_in != 0` (`\uD83D\|uDE00` starts at `s_c - 7`).
    for d in (6..=11).rev() {
        if let Some(p) = s_c.checked_sub(d)
            && is_unescaped_high_surrogate_at(src, plans, prev_wave_last_plan, p, open_q, c)
            && !p.checked_sub(6).is_some_and(|p2| {
                is_unescaped_high_surrogate_at(src, plans, prev_wave_last_plan, p2, open_q, c)
            })
        {
            match validate_escape_at(src, p) {
                Ok((np, _)) if np > s_c => return np.min(seg_end),
                Ok(_) => {}
                Err(_) => return seg_end,
            }
        }
    }

    if plans[c].esc_in != 0 && s_c > open_q + 1 {
        return validate_escape_at(src, s_c - 1).map_or(seg_end, |(np, _)| np.min(seg_end));
    }

    for d in (2..=5).rev() {
        if let Some(p) = s_c.checked_sub(d)
            && p > open_q
            && p + 2 <= src.len()
            && src[p] == b'\\'
            && src[p + 1] == b'u'
            && !is_byte_escaped(src, plans, prev_wave_last_plan, p, c)
        {
            return match validate_escape_at(src, p) {
                Ok((np, _)) if np > s_c => np.min(seg_end),
                Ok(_) => s_c,
                Err(_) => seg_end,
            };
        }
    }

    if (src[s_c] & 0xC0) == 0x80 {
        for d in 1..=3 {
            if let Some(p) = s_c.checked_sub(d)
                && p > open_q
                && src[p] >= 0xC0
            {
                if let Ok(np) = validate_utf8_char_at(src, p)
                    && np > s_c
                {
                    return np.min(seg_end);
                }
                break;
            }
        }
    }
    s_c
}

#[inline(always)]
fn block_special_slice(masks: &[BlockMasks], b: usize, bit_lo: usize, bit_hi: usize) -> u64 {
    let hi_mask = if bit_hi == 64 {
        !0u64
    } else {
        (1u64 << bit_hi) - 1
    };
    masks[b].special & hi_mask & (!0u64 << bit_lo)
}

#[inline(always)]
fn block_has_bs_ctrl(bs_ctrl_bits: &[u64], b: usize) -> bool {
    (bs_ctrl_bits[b >> 6] & (1u64 << (b & 63))) != 0
}

#[inline(always)]
fn validate_block_by_mask(
    src: &[u8],
    blk_abs: usize,
    blk_end: usize,
    mut sp: u64,
    check_utf8: bool,
) -> Result<(usize, bool, bool), ParseError> {
    let (mut has_bs, mut has_na, mut next_p) = (false, false, blk_end);
    while sp != 0 {
        let q = blk_abs + (sp.trailing_zeros() as usize);
        let nq = match src[q] {
            b'\\' => {
                has_bs = true;
                let (np, esc_na) = validate_escape_at(src, q)?;
                has_na |= esc_na;
                np
            }
            0..=0x1F => return Err(ParseError::new(q, ParseErrorKind::InvalidControlChar)),
            _ => {
                has_na = true;
                if check_utf8 {
                    validate_utf8_char_at(src, q)?
                } else {
                    q + 1
                }
            }
        };
        if nq >= blk_end {
            next_p = nq;
            break;
        }
        sp &= !0u64 << (nq - blk_abs);
    }
    Ok((next_p, has_bs, has_na))
}

/// Validates string span `[seg_start, seg_end)` using Phase 1A `BlockMasks` and `bs_ctrl_bits`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn validate_string_span_fast(
    src: &[u8],
    chunk_start: usize,
    masks: &[BlockMasks],
    bs_ctrl_bits: &[u64],
    seg_start: usize,
    seg_end: usize,
    check_utf8: bool,
    chunk_has_bs_or_ctrl: bool,
) -> Result<u8, ParseError> {
    if seg_start >= seg_end {
        return Ok(0);
    }
    let (rel_lo, rel_hi) = (seg_start - chunk_start, seg_end - chunk_start);
    let (b_lo, b_hi) = (rel_lo >> 6, (rel_hi - 1) >> 6);

    if b_lo == b_hi {
        let sp = block_special_slice(masks, b_lo, rel_lo & 63, rel_hi - (b_lo << 6));
        if sp == 0 {
            return Ok(0);
        }
        if !block_has_bs_ctrl(bs_ctrl_bits, b_lo) && !check_utf8 {
            return Ok(STR_FLAG_HAS_NON_ASCII);
        }
        let (_, has_bs, has_na) =
            validate_block_by_mask(src, chunk_start + (b_lo << 6), seg_end, sp, check_utf8)?;
        return Ok(pack_str_flags(has_bs, has_na));
    }

    let (mut any_special, mut need_scan) = (false, false);
    for b in b_lo..=b_hi {
        let bit_lo = if b == b_lo { rel_lo & 63 } else { 0 };
        let bit_hi = if b == b_hi { rel_hi - (b_hi << 6) } else { 64 };
        if block_special_slice(masks, b, bit_lo, bit_hi) != 0 {
            any_special = true;
            if check_utf8 || (chunk_has_bs_or_ctrl && block_has_bs_ctrl(bs_ctrl_bits, b)) {
                need_scan = true;
                break;
            }
        }
    }
    if !any_special {
        return Ok(0);
    }
    if !need_scan {
        return Ok(STR_FLAG_HAS_NON_ASCII);
    }

    let (mut has_bs, mut has_na, mut p) = (false, false, seg_start);
    while p < seg_end {
        let b = (p - chunk_start) >> 6;
        let blk_abs = chunk_start + (b << 6);
        let blk_end = (blk_abs + 64).min(seg_end);
        let sp = block_special_slice(masks, b, (p - chunk_start) & 63, blk_end - blk_abs);
        if sp == 0 {
            p = blk_end;
        } else if !check_utf8 && !block_has_bs_ctrl(bs_ctrl_bits, b) {
            has_na = true;
            p = blk_end;
        } else {
            let (np, hb, hna) = validate_block_by_mask(src, blk_abs, blk_end, sp, check_utf8)?;
            has_bs |= hb;
            has_na |= hna;
            p = np;
        }
    }
    Ok(pack_str_flags(has_bs, has_na))
}

/// Finds the first unescaped `"` strictly after `open_q` within chunk `c`.
#[inline(always)]
pub(super) fn find_close_quote_in_chunk(
    chunk_start: usize,
    masks: &[BlockMasks],
    open_q: usize,
) -> Option<usize> {
    let rel = open_q - chunk_start;
    let (mut b, bit) = (rel >> 6, rel & 63);
    if bit < 63 {
        let rem = masks[b].q_unesc & (!0u64 << (bit + 1));
        if rem != 0 {
            return Some(chunk_start + (b << 6) + (rem.trailing_zeros() as usize));
        }
    }
    b += 1;
    while b < masks.len() {
        let q = masks[b].q_unesc;
        if q != 0 {
            return Some(chunk_start + (b << 6) + (q.trailing_zeros() as usize));
        }
        b += 1;
    }
    None
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum NumDfaState {
    AfterMinus = 0,
    AfterZero = 1,
    IntDigits = 2,
    AfterDot = 3,
    FracDigits = 4,
    AfterExp = 5,
    AfterExpSign = 6,
    ExpDigits = 7,
    Err = 8,
}

impl NumDfaState {
    #[inline(always)]
    pub(super) const fn step(self, b: u8) -> Self {
        match (self, b) {
            (Self::AfterMinus, b'0') => Self::AfterZero,
            (Self::AfterMinus, b'1'..=b'9') | (Self::IntDigits, b'0'..=b'9') => Self::IntDigits,
            (Self::AfterZero | Self::IntDigits, b'.') => Self::AfterDot,
            (Self::AfterZero | Self::IntDigits | Self::FracDigits, b'e' | b'E') => Self::AfterExp,
            (Self::AfterDot | Self::FracDigits, b'0'..=b'9') => Self::FracDigits,
            (Self::AfterExp, b'+' | b'-') => Self::AfterExpSign,
            (Self::AfterExp | Self::AfterExpSign | Self::ExpDigits, b'0'..=b'9') => Self::ExpDigits,
            _ => Self::Err,
        }
    }

    #[inline(always)]
    pub(super) const fn is_accepting(self) -> bool {
        matches!(
            self,
            Self::AfterZero | Self::IntDigits | Self::FracDigits | Self::ExpDigits
        )
    }

    #[inline(always)]
    pub(super) const fn is_follow_err(self, bad_b: u8) -> bool {
        self.is_accepting() && !(matches!(self, Self::AfterZero) && bad_b.is_ascii_digit())
    }
}

/// Runs the 8-state number DFA across `bytes`, returning `(end_state, prev_state, err_idx, has_fe)`.
#[inline]
pub(super) fn num_dfa_run_slice(
    bytes: &[u8],
    mut state: NumDfaState,
) -> (NumDfaState, NumDfaState, usize, bool) {
    let mut has_fe = false;
    for (i, &b) in bytes.iter().enumerate() {
        let next = state.step(b);
        if next == NumDfaState::Err {
            return (NumDfaState::Err, state, i, has_fe);
        }
        has_fe |= matches!(next, NumDfaState::AfterDot | NumDfaState::AfterExp);
        state = next;
    }
    (state, state, bytes.len(), has_fe)
}
