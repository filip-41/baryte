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
    let mut i = 0;
    while i < raw.len() {
        let b = raw[i];
        if b != b'\\' {
            out.push(b);
            i += 1;
            continue;
        }
        if i + 1 >= raw.len() {
            return Err(ParseErrorKind::UnexpectedEof);
        }
        let esc = raw[i + 1];
        match esc {
            b'"' | b'\\' | b'/' => {
                out.push(esc);
                i += 2;
            }
            b'b' => {
                out.push(0x08);
                i += 2;
            }
            b'f' => {
                out.push(0x0C);
                i += 2;
            }
            b'n' => {
                out.push(b'\n');
                i += 2;
            }
            b'r' => {
                out.push(b'\r');
                i += 2;
            }
            b't' => {
                out.push(b'\t');
                i += 2;
            }
            b'u' => {
                if i + 6 > raw.len() {
                    return Err(ParseErrorKind::UnexpectedEof);
                }
                let hi = decode_hex4_bytes(raw[i + 2], raw[i + 3], raw[i + 4], raw[i + 5])
                    .ok_or(ParseErrorKind::InvalidUnicodeEscape)?;
                i += 6;
                let cp = if (0xD800..=0xDBFF).contains(&hi) {
                    if i + 6 > raw.len() {
                        let truncated = i == raw.len()
                            || (raw[i] == b'\\' && raw.get(i + 1).is_none_or(|&b| b == b'u'));
                        return Err(if truncated {
                            ParseErrorKind::UnexpectedEof
                        } else {
                            ParseErrorKind::InvalidUnicodeEscape
                        });
                    }
                    if raw[i] != b'\\' || raw[i + 1] != b'u' {
                        return Err(ParseErrorKind::InvalidUnicodeEscape);
                    }
                    let lo = decode_hex4_bytes(raw[i + 2], raw[i + 3], raw[i + 4], raw[i + 5])
                        .ok_or(ParseErrorKind::InvalidUnicodeEscape)?;
                    if !(0xDC00..=0xDFFF).contains(&lo) {
                        return Err(ParseErrorKind::InvalidUnicodeEscape);
                    }
                    i += 6;
                    0x10000 + ((u32::from(hi - 0xD800) << 10) | u32::from(lo - 0xDC00))
                } else if (0xDC00..=0xDFFF).contains(&hi) {
                    return Err(ParseErrorKind::InvalidUnicodeEscape);
                } else {
                    u32::from(hi)
                };
                if let Some(ch) = char::from_u32(cp) {
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
            _ => return Err(ParseErrorKind::InvalidEscape),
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
