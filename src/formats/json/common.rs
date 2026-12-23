//! Shared RFC 8259 scalar helpers, container-state bit-packing, and lookup tables.

use alloc::vec::Vec;

use crate::model::{
    DEFAULT_MAX_DEPTH, NodeKind, ParseError, ParseErrorKind, decode_hex4_bytes, hex_nibble,
};

/// Polling cadence (power of 2) for `CancelToken::is_cancelled()` in stream loops.
pub(super) const CANCEL_CHECK_INTERVAL: u64 = 64;

/// Configuration for strict RFC 8259 JSON parsing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParseOptions {
    /// Maximum container nesting depth (`0` rejects all containers).
    /// Defaults to [`DEFAULT_MAX_DEPTH`] (`10_000`).
    pub max_depth: usize,
    /// When `true` (default), strips a leading UTF-8 BOM (`EF BB BF`) at byte offset `0`.
    pub allow_bom: bool,
    /// When `true`, stops immediately after the first root value instead of rejecting trailing
    /// non-whitespace bytes (useful for concatenated JSON streams). Defaults to `false`.
    pub allow_trailing: bool,
}

impl Default for ParseOptions {
    #[inline]
    fn default() -> Self {
        Self {
            max_depth: DEFAULT_MAX_DEPTH,
            allow_bom: true,
            allow_trailing: false,
        }
    }
}

// `dk` packs `(depth << 1) | cur_is_obj` into one register so comma/close dispatch avoids reading
// the container stack. Close bytes (`']'` = 0x5D, `'}'` = 0x7D) differ strictly in bit 5 (0x20).

#[inline(always)]
pub(super) const fn pack_dk(depth: usize, is_obj: bool) -> usize {
    (depth << 1) | (is_obj as usize)
}

#[inline(always)]
pub(super) const fn dk_depth(dk: usize) -> usize {
    dk >> 1
}

#[inline(always)]
pub(super) const fn dk_is_obj(dk: usize) -> bool {
    (dk & 1) != 0
}

#[inline(always)]
pub(super) const fn dk_close_byte(dk: usize) -> u8 {
    b']' | (((dk & 1) as u8) << 5)
}

#[inline(always)]
pub(super) const fn is_obj_close(close_byte: u8) -> bool {
    (close_byte & 0x20) != 0
}

#[inline(always)]
pub(super) const fn dk_from_parent(depth: usize, parent_close: u8) -> usize {
    (depth << 1) | (((parent_close >> 5) & 1) as usize)
}

/// Lookup table for single-byte RFC 8259 escapes (`\" \\ \/ \b \f \n \r \t`).
static SIMPLE_ESC_LUT: [u8; 256] = {
    let mut t = [0u8; 256];
    t[b'"' as usize] = 1;
    t[b'\\' as usize] = 1;
    t[b'/' as usize] = 1;
    t[b'b' as usize] = 1;
    t[b'f' as usize] = 1;
    t[b'n' as usize] = 1;
    t[b'r' as usize] = 1;
    t[b't' as usize] = 1;
    t
};

#[cold]
#[inline(never)]
pub(super) fn push_overflow<T>(ovf: &mut Vec<T>, v: T, off: usize) -> Result<(), ParseError> {
    if ovf.try_reserve(1).is_err() {
        return Err(ParseError::new(off, ParseErrorKind::OutOfMemory));
    }
    ovf.push(v);
    Ok(())
}

#[inline(always)]
#[must_use]
pub(super) const fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

/// Context-aware RFC 8259 follow-delimiter check after a completed JSON value:
/// - Inside Object (`dk >= 2 && dk_is_obj(dk)`): `ws | ',' | '}'`
/// - Inside Array (`dk >= 2 && !dk_is_obj(dk)`): `ws | ',' | ']'`
/// - At root with `!allow_trailing`: `ws` (EOF checked by caller)
/// - At root with `allow_trailing`:
///   - after self-delimiting tokens (`"`, `}`, `]`): unconditionally valid
///   - after numbers / literals: `ws | '{' | '[' | '"'` (rejects `123abc`, `truefalse`, `1\x1e2`)
#[inline(always)]
#[must_use]
pub(super) const fn is_valid_value_follow(
    b: u8,
    dk: usize,
    allow_trailing: bool,
    self_delimiting: bool,
) -> bool {
    if dk >= 2 {
        is_ws(b) || b == b',' || b == dk_close_byte(dk)
    } else if !allow_trailing {
        is_ws(b)
    } else if self_delimiting {
        true
    } else {
        is_ws(b) || matches!(b, b'{' | b'[' | b'"')
    }
}

/// Sets bit 7 of the lowest non-digit byte in `w` (`b < b'0' || b > b'9'`).
#[inline(always)]
#[must_use]
pub(super) const fn non_digit_bytes(w: u64) -> u64 {
    let a = w.wrapping_sub(0x3030_3030_3030_3030);
    let b = w.wrapping_add(0x4646_4646_4646_4646);
    (a | b) & 0x8080_8080_8080_8080
}

/// Parses 4 ASCII hex digits at `p`, reporting the exact bad byte (`InvalidUnicodeEscape`)
/// or EOF truncation (`UnexpectedEof` at `end`).
///
/// # Safety
/// Caller must ensure `p <= end` point into the same readable allocation.
#[inline(always)]
unsafe fn parse_hex4_or_eof(
    p: *const u8,
    end: *const u8,
) -> Result<u16, (*const u8, ParseErrorKind)> {
    // SAFETY: Caller guarantees `p <= end`; all reads are guarded by `rem`.
    unsafe {
        let rem = end.offset_from(p) as usize;
        if rem >= 4
            && let Some(v) = decode_hex4_bytes(*p, *p.add(1), *p.add(2), *p.add(3))
        {
            return Ok(v);
        }
        let check = rem.min(4);
        for i in 0..check {
            if hex_nibble(*p.add(i)) & 0xF0 != 0 {
                return Err((p.add(i), ParseErrorKind::InvalidUnicodeEscape));
            }
        }
        Err((end, ParseErrorKind::UnexpectedEof))
    }
}

/// Validates a single RFC 8259 escape sequence starting at `p` (`*p == b'\\'`).
/// Enforces strict UTF-16 surrogate pairing (reporting broken surrogate pairs consistently at `p`),
/// classifies truncated escapes at EOF as `UnexpectedEof`, and returns `(next_ptr, decoded_is_non_ascii)`.
///
/// # Safety
/// Caller must ensure `p < end` point into the same readable allocation.
#[inline(always)]
pub(super) unsafe fn validate_escape_ptr(
    p: *const u8,
    end: *const u8,
) -> Result<(*const u8, bool), (*const u8, ParseErrorKind)> {
    // SAFETY: All pointer reads are bounded against `end`.
    unsafe {
        if end.offset_from(p) < 2 {
            return Err((end, ParseErrorKind::UnexpectedEof));
        }
        let esc = *p.add(1);
        if SIMPLE_ESC_LUT[esc as usize] != 0 {
            return Ok((p.add(2), false));
        }
        if esc == b'u' {
            let hi = parse_hex4_or_eof(p.add(2), end)?;
            if (0xD800..=0xDBFF).contains(&hi) {
                let rem = end.offset_from(p) as usize;
                if rem == 6 {
                    return Err((end, ParseErrorKind::UnexpectedEof));
                }
                if *p.add(6) != b'\\' {
                    return Err((p, ParseErrorKind::InvalidUnicodeEscape));
                }
                if rem == 7 {
                    return Err((end, ParseErrorKind::UnexpectedEof));
                }
                if *p.add(7) != b'u' {
                    return Err((p, ParseErrorKind::InvalidUnicodeEscape));
                }
                // Progressive low-surrogate check (`0xDC00..=0xDFFF`): immediately rejects
                // ill-formed prefixes at EOF (e.g. `\uD800\u0`) while returning `UnexpectedEof`
                // for valid truncated prefixes (e.g. `\uD800\uDC`), reporting all broken pairs at `p`.
                for i in 0..4 {
                    if rem <= 8 + i {
                        return Err((end, ParseErrorKind::UnexpectedEof));
                    }
                    let d = hex_nibble(*p.add(8 + i));
                    let ok = match i {
                        0 => d == 0xD,
                        1 => (0xC..=0xF).contains(&d),
                        _ => d < 16,
                    };
                    if !ok {
                        return Err((p, ParseErrorKind::InvalidUnicodeEscape));
                    }
                }
                return Ok((p.add(12), true));
            }
            if (0xDC00..=0xDFFF).contains(&hi) {
                return Err((p, ParseErrorKind::InvalidUnicodeEscape));
            }
            return Ok((p.add(6), hi >= 0x80));
        }
        Err((p.add(1), ParseErrorKind::InvalidEscape))
    }
}

/// Validates `true`, `false`, or `null` starting at `p` (`p < end`).
/// Matches strictly the literal bytes (follow delimiters are judged by the caller, matching
/// numbers and strings). Truncated prefixes at EOF return `UnexpectedEof` at `end`; typoed
/// literals point at the exact first mismatching byte.
///
/// # Safety
/// Caller must ensure `p < end` point into the same readable allocation.
#[inline(always)]
pub(super) unsafe fn scan_literal_ptr(
    p: *const u8,
    end: *const u8,
) -> Result<(*const u8, NodeKind), (*const u8, ParseErrorKind)> {
    const TRUE_W: u32 = u32::from_le_bytes(*b"true");
    const NULL_W: u32 = u32::from_le_bytes(*b"null");
    const FALS_W: u32 = u32::from_le_bytes(*b"fals");

    // SAFETY: Caller guarantees `p < end`; all reads are guarded by `rem`.
    unsafe {
        let rem = end.offset_from(p) as usize;
        if rem >= 4 {
            let w = p.cast::<u32>().read_unaligned();
            if w == TRUE_W {
                return Ok((p.add(4), NodeKind::True));
            }
            if w == NULL_W {
                return Ok((p.add(4), NodeKind::Null));
            }
            if w == FALS_W {
                if rem == 4 {
                    return Err((end, ParseErrorKind::UnexpectedEof));
                }
                if *p.add(4) == b'e' {
                    return Ok((p.add(5), NodeKind::False));
                }
                return Err((p.add(4), ParseErrorKind::InvalidLiteral));
            }
        }
        let expected: &[u8] = match *p {
            b't' => b"true",
            b'f' => b"false",
            b'n' => b"null",
            _ => return Err((p, ParseErrorKind::UnexpectedByte)),
        };
        let check = rem.min(expected.len());
        for (i, &want) in expected.iter().enumerate().take(check) {
            if *p.add(i) != want {
                return Err((p.add(i), ParseErrorKind::InvalidLiteral));
            }
        }
        Err((end, ParseErrorKind::UnexpectedEof))
    }
}
