//! Boundary-straddling string/scalar validation and giant-number DFA for parallel JSON parsing.
//!
//! Reuses `formats::json::common::{validate_escape_ptr, scan_literal_ptr}`,
//! `formats::json::scan::scan_number_ptr`, and `kern::json::validate_utf8_char_scalar`.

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
    let ch = src[start];
    if ch == b'-' || ch.wrapping_sub(b'0') < 10 {
        scan_number_at(src, start).map(|(end, fl)| (end, NodeKind::Number, fl))
    } else if ch == b't' || ch == b'f' || ch == b'n' {
        scan_literal_at(src, start).map(|(end, k)| (end, k, 0u16))
    } else {
        Err(ParseError::new(start, ParseErrorKind::UnexpectedByte))
    }
}

/// Scans an RFC 8259 number starting at `src[start]` via `formats::json::scan::scan_number_ptr`.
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

/// Scans `true`, `false`, or `null` at `src[start]` via `formats::json::common::scan_literal_ptr`.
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

/// Exact `O(1)`-amortized check whether byte `p` is preceded by an odd number of `\` bytes.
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
        // Invariant: `find_str_chunk_resume` looks back at most 17 bytes (`d <= 11`, `p - 6`),
        // and every non-final chunk has length >= 64, so `prev` always covers `p`.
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
    if p <= open_q || p + 6 > src.len() {
        return false;
    }
    if src[p] != b'\\'
        || src[p + 1] != b'u'
        || is_byte_escaped(src, plans, prev_wave_last_plan, p, c_hint)
    {
        return false;
    }
    matches!(
        decode_hex4_bytes(src[p + 2], src[p + 3], src[p + 4], src[p + 5]),
        Some(0xD800..=0xDBFF)
    )
}

/// Computes the exact start offset `>= s_c` inside chunk `c` for validating a straddling string
/// (`str_in[c] == true`), skipping continuation bytes of any escape or UTF-8 sequence owned by
/// chunk `c - 1` (including the double-high-surrogate guard `\uD83D\uD83D|\uDE00`).
pub(super) fn find_str_chunk_resume(
    src: &[u8],
    plans: &[ChunkPlan],
    prev_wave_last_plan: Option<ChunkPlan>,
    c: usize,
    seg_end: usize,
) -> usize {
    let s_c = plans[c].start;
    let open_q = plans[c].prev_quote_before;
    if s_c >= seg_end || open_q == usize::MAX {
        return s_c;
    }

    // Check preceding high surrogates BEFORE `esc_in != 0`, because `\uD83D\ | uDE00` has
    // `esc_in == 1` at `s_c` (from the low surrogate's `\`) while the pair starts at `s_c - 7`.
    for d in (6..=11).rev() {
        if s_c >= d {
            let p = s_c - d;
            if p > open_q
                && is_unescaped_high_surrogate_at(src, plans, prev_wave_last_plan, p, open_q, c)
            {
                let prev_also_hi = p >= 6
                    && is_unescaped_high_surrogate_at(
                        src,
                        plans,
                        prev_wave_last_plan,
                        p - 6,
                        open_q,
                        c,
                    );
                if !prev_also_hi {
                    if let Ok((np, _)) = validate_escape_at(src, p) {
                        if np > s_c {
                            return np.min(seg_end);
                        }
                    } else {
                        return seg_end;
                    }
                }
            }
        }
    }

    if plans[c].esc_in != 0 && s_c > open_q + 1 {
        return match validate_escape_at(src, s_c - 1) {
            Ok((np, _)) => np.min(seg_end),
            Err(_) => seg_end,
        };
    }

    for d in (2..=5).rev() {
        if s_c >= d {
            let p = s_c - d;
            if p > open_q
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
    }

    if (src[s_c] & 0xC0) == 0x80 {
        for d in 1..=3 {
            if s_c >= d {
                let p = s_c - d;
                if p > open_q && src[p] >= 0xC0 {
                    if let Ok(np) = validate_utf8_char_at(src, p)
                        && np > s_c
                    {
                        return np.min(seg_end);
                    }
                    break;
                }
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

/// Walks set bits of `sp` (exact positions of `\`, `< 0x20`, `>= 0x80` inside 64 B block `b`)
/// directly via `trailing_zeros()`, skipping clean ASCII bytes with zero byte loads.
/// Returns `(next_abs_pos, has_bs, has_non_ascii)` where `next_abs_pos >= blk_end`.
#[inline(always)]
fn validate_block_by_mask(
    src: &[u8],
    blk_abs: usize,
    blk_end: usize,
    mut sp: u64,
    check_utf8: bool,
) -> Result<(usize, bool, bool), ParseError> {
    let mut has_bs = false;
    let mut has_na = false;
    let mut next_p = blk_end;
    while sp != 0 {
        let bit = sp.trailing_zeros() as usize;
        let q = blk_abs + bit;
        let byte = src[q];
        let nq = if byte == b'\\' {
            has_bs = true;
            let (np, esc_na) = validate_escape_at(src, q)?;
            has_na |= esc_na;
            np
        } else if byte < 0x20 {
            return Err(ParseError::new(q, ParseErrorKind::InvalidControlChar));
        } else {
            has_na = true;
            if check_utf8 {
                validate_utf8_char_at(src, q)?
            } else {
                q + 1
            }
        };
        if nq >= blk_end {
            next_p = nq;
            break;
        }
        let rel_nq = nq - blk_abs;
        sp &= !0u64 << rel_nq;
    }
    Ok((next_p, has_bs, has_na))
}

/// Validates string span `[seg_start, seg_end)` using Phase 1A `BlockMasks` (`special`) and
/// `bs_ctrl_bits` so pure-ASCII and escape-free UTF-8 spans require zero per-byte scanning, and
/// escaped blocks jump directly from special byte to special byte via `sp.trailing_zeros()`.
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
    let rel_lo = seg_start - chunk_start;
    let rel_hi = seg_end - chunk_start;
    let b_lo = rel_lo >> 6;
    let b_hi = (rel_hi - 1) >> 6;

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

    let mut any_special = false;
    let mut need_scan = false;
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

    let mut has_bs = false;
    let mut has_na = false;
    let mut p = seg_start;
    while p < seg_end {
        let b = (p - chunk_start) >> 6;
        let blk_abs = chunk_start + (b << 6);
        let blk_end = (blk_abs + 64).min(seg_end);
        let sp = block_special_slice(masks, b, (p - chunk_start) & 63, blk_end - blk_abs);
        if sp == 0 {
            p = blk_end;
            continue;
        }
        if !check_utf8 && !block_has_bs_ctrl(bs_ctrl_bits, b) {
            has_na = true;
            p = blk_end;
            continue;
        }
        let (np, hb, hna) = validate_block_by_mask(src, blk_abs, blk_end, sp, check_utf8)?;
        has_bs |= hb;
        has_na |= hna;
        p = np;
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
    let mut b = rel >> 6;
    let bit = rel & 63;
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

// -----------------------------------------------------------------------------
// 8-state RFC 8259 number DFA for multi-chunk numbers (> chunk_size bytes).
// -----------------------------------------------------------------------------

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
        match self {
            Self::AfterMinus => {
                if b == b'0' {
                    Self::AfterZero
                } else if b.wrapping_sub(b'1') < 9 {
                    Self::IntDigits
                } else {
                    Self::Err
                }
            }
            Self::AfterZero => {
                if b == b'.' {
                    Self::AfterDot
                } else if (b | 0x20) == b'e' {
                    Self::AfterExp
                } else {
                    Self::Err
                }
            }
            Self::IntDigits => {
                if b.wrapping_sub(b'0') < 10 {
                    Self::IntDigits
                } else if b == b'.' {
                    Self::AfterDot
                } else if (b | 0x20) == b'e' {
                    Self::AfterExp
                } else {
                    Self::Err
                }
            }
            Self::AfterDot | Self::FracDigits => {
                if b.wrapping_sub(b'0') < 10 {
                    Self::FracDigits
                } else if matches!(self, Self::FracDigits) && (b | 0x20) == b'e' {
                    Self::AfterExp
                } else {
                    Self::Err
                }
            }
            Self::AfterExp => {
                if b == b'+' || b == b'-' {
                    Self::AfterExpSign
                } else if b.wrapping_sub(b'0') < 10 {
                    Self::ExpDigits
                } else {
                    Self::Err
                }
            }
            Self::AfterExpSign | Self::ExpDigits => {
                if b.wrapping_sub(b'0') < 10 {
                    Self::ExpDigits
                } else {
                    Self::Err
                }
            }
            Self::Err => Self::Err,
        }
    }

    #[inline(always)]
    pub(super) const fn is_accepting(self) -> bool {
        matches!(
            self,
            Self::AfterZero | Self::IntDigits | Self::FracDigits | Self::ExpDigits
        )
    }

    /// Returns `true` when `bad_b` terminated a valid number (grammar/trailing follow error
    /// rather than `InvalidNumber`, excluding leading zero `01`).
    #[inline(always)]
    pub(super) const fn is_follow_err(self, bad_b: u8) -> bool {
        self.is_accepting() && !(matches!(self, Self::AfterZero) && bad_b.wrapping_sub(b'0') < 10)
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
        if matches!(next, NumDfaState::AfterDot | NumDfaState::AfterExp) {
            has_fe = true;
        }
        state = next;
    }
    (state, state, bytes.len(), has_fe)
}
