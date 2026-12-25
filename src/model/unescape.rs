//! RFC 8259 JSON string unescaping and hex decoding helpers.

use alloc::vec::Vec;

use super::ParseErrorKind;

static HEX_VAL: [u8; 256] = {
    let mut t = [0xFFu8; 256];
    let mut i = 0u8;
    while i < 10 {
        t[(b'0' + i) as usize] = i;
        i += 1;
    }
    let mut i = 0u8;
    while i < 6 {
        t[(b'a' + i) as usize] = 10 + i;
        t[(b'A' + i) as usize] = 10 + i;
        i += 1;
    }
    t
};

#[cfg_attr(not(feature = "fmt-json"), allow(dead_code))]
#[inline(always)]
pub(crate) const fn hex_nibble(b: u8) -> u8 {
    HEX_VAL[b as usize]
}

#[inline(always)]
pub(crate) const fn decode_hex4_bytes(b0: u8, b1: u8, b2: u8, b3: u8) -> Option<u16> {
    let d0 = HEX_VAL[b0 as usize];
    let d1 = HEX_VAL[b1 as usize];
    let d2 = HEX_VAL[b2 as usize];
    let d3 = HEX_VAL[b3 as usize];
    if (d0 | d1 | d2 | d3) & 0xF0 != 0 {
        return None;
    }
    Some(((d0 as u16) << 12) | ((d1 as u16) << 8) | ((d2 as u16) << 4) | (d3 as u16))
}

static ESC_LUT: [u8; 256] = {
    let mut t = [0u8; 256];
    t[b'"' as usize] = b'"';
    t[b'\\' as usize] = b'\\';
    t[b'/' as usize] = b'/';
    t[b'b' as usize] = 0x08;
    t[b'f' as usize] = 0x0C;
    t[b'n' as usize] = b'\n';
    t[b'r' as usize] = b'\r';
    t[b't' as usize] = b'\t';
    t
};

/// Appends the unescaped UTF-8 contents of an RFC 8259 string span (excluding surrounding quotes)
/// onto `out`.
///
/// Validates all escape sequences and UTF-16 surrogate pairs strictly, returning
/// [`ParseErrorKind::InvalidEscape`], [`ParseErrorKind::InvalidUnicodeEscape`],
/// [`ParseErrorKind::UnexpectedEof`], or [`ParseErrorKind::OutOfMemory`].
pub fn unescape_json_string_append(raw: &[u8], out: &mut Vec<u8>) -> Result<(), ParseErrorKind> {
    if out.try_reserve(raw.len()).is_err() {
        return Err(ParseErrorKind::OutOfMemory);
    }
    let len = raw.len();
    let mut i = 0usize;
    while i < len {
        // Peel up to 4 literal bytes inline so dense escapes (`"ab\n"`) skip `memchr` call overhead.
        let quick_end = (i + 4).min(len);
        while i < quick_end {
            let b = raw[i];
            if b == b'\\' {
                break;
            }
            out.push(b);
            i += 1;
        }
        if i == quick_end {
            if i >= len {
                return Ok(());
            }
            let Some(rel) = memchr::memchr(b'\\', &raw[i..]) else {
                out.extend_from_slice(&raw[i..]);
                return Ok(());
            };
            if rel != 0 {
                out.extend_from_slice(&raw[i..i + rel]);
                i += rel;
            }
        }
        if i + 1 >= len {
            return Err(ParseErrorKind::UnexpectedEof);
        }
        let esc = raw[i + 1];
        let mapped = ESC_LUT[esc as usize];
        if mapped != 0 {
            out.push(mapped);
            i += 2;
            continue;
        }
        if esc != b'u' {
            return Err(ParseErrorKind::InvalidEscape);
        }
        loop {
            let Some(&[_, _, h0, h1, h2, h3]) = raw.get(i..i + 6) else {
                return Err(ParseErrorKind::UnexpectedEof);
            };
            let hi =
                decode_hex4_bytes(h0, h1, h2, h3).ok_or(ParseErrorKind::InvalidUnicodeEscape)?;
            i += 6;
            if hi < 0x80 {
                out.push(hi as u8);
            } else if hi < 0x800 {
                out.extend_from_slice(&[(0xC0 | (hi >> 6)) as u8, (0x80 | (hi & 0x3F)) as u8]);
            } else if (hi & 0xF800) != 0xD800 {
                out.extend_from_slice(&[
                    (0xE0 | (hi >> 12)) as u8,
                    (0x80 | ((hi >> 6) & 0x3F)) as u8,
                    (0x80 | (hi & 0x3F)) as u8,
                ]);
            } else {
                if hi >= 0xDC00 {
                    return Err(ParseErrorKind::InvalidUnicodeEscape);
                }
                let Some(&[p0, p1, l0, l1, l2, l3]) = raw.get(i..i + 6) else {
                    let truncated =
                        i == len || (raw[i] == b'\\' && raw.get(i + 1).is_none_or(|&b| b == b'u'));
                    return Err(if truncated {
                        ParseErrorKind::UnexpectedEof
                    } else {
                        ParseErrorKind::InvalidUnicodeEscape
                    });
                };
                if p0 != b'\\' || p1 != b'u' {
                    return Err(ParseErrorKind::InvalidUnicodeEscape);
                }
                let lo = decode_hex4_bytes(l0, l1, l2, l3)
                    .ok_or(ParseErrorKind::InvalidUnicodeEscape)?;
                if (lo & 0xFC00) != 0xDC00 {
                    return Err(ParseErrorKind::InvalidUnicodeEscape);
                }
                i += 6;
                let cp = 0x10000 + ((u32::from(hi - 0xD800) << 10) | u32::from(lo - 0xDC00));
                out.extend_from_slice(&[
                    (0xF0 | (cp >> 18)) as u8,
                    (0x80 | ((cp >> 12) & 0x3F)) as u8,
                    (0x80 | ((cp >> 6) & 0x3F)) as u8,
                    (0x80 | (cp & 0x3F)) as u8,
                ]);
            }
            if !(i + 1 < len && raw[i] == b'\\' && raw[i + 1] == b'u') {
                break;
            }
        }
    }
    Ok(())
}

/// Clears `out` and decodes an RFC 8259 string span (excluding surrounding quotes) into it.
#[inline]
pub fn unescape_json_string(raw: &[u8], out: &mut Vec<u8>) -> Result<(), ParseErrorKind> {
    out.clear();
    unescape_json_string_append(raw, out)
}
