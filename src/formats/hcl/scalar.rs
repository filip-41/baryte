//! HCL2 identifier validation, quoted string and heredoc decoding, numeric parsing,
//! and value formatting helpers (`no_std + alloc`, `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use alloc::borrow::Cow;
use alloc::string::String;
use alloc::vec::Vec;

use crate::model::cst::TokenKind as TK;
use crate::model::cst::driver::ValueSpec;
use crate::model::cst::layout::EditError;
use crate::model::cst::tree::token_flags as TF;
use crate::model::write::{write_f64_display_bytes, write_i64_bytes};

/// Decoded HCL2 numeric literal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum HclNumber {
    /// Signed 64-bit integer.
    Int(i64),
    /// IEEE-754 64-bit floating-point number.
    Float(f64),
}

#[inline]
pub(crate) const fn is_ident_start_ascii(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

#[inline]
pub(crate) const fn is_ident_cont_ascii(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
}

/// Returns `true` if `s` is a valid non-empty HCL2 identifier.
#[must_use]
pub fn is_hcl_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if first.is_ascii() {
        if !is_ident_start_ascii(first as u8) {
            return false;
        }
    } else if !first.is_alphabetic() {
        return false;
    }
    chars.all(|c| {
        if c.is_ascii() {
            is_ident_cont_ascii(c as u8)
        } else {
            c.is_alphabetic() || c.is_numeric()
        }
    })
}

/// Scans an HCL2 identifier starting at `src[start]`, returning its exclusive end offset (or
/// `None` if `start` does not begin an identifier).
pub(crate) fn scan_ident_end(src: &[u8], start: usize) -> Result<Option<usize>, EditError> {
    let Some(&b) = src.get(start) else {
        return Ok(None);
    };
    let mut i = start;
    if b < 0x80 {
        if !is_ident_start_ascii(b) {
            return Ok(None);
        }
        i += 1;
    } else {
        let s = core::str::from_utf8(&src[i..]).map_err(|_| EditError::SyntaxError)?;
        let ch = s.chars().next().ok_or(EditError::SyntaxError)?;
        if !ch.is_alphabetic() {
            return Ok(None);
        }
        i += ch.len_utf8();
    }
    while i < src.len() {
        let c = src[i];
        if c < 0x80 {
            if !is_ident_cont_ascii(c) {
                break;
            }
            i += 1;
        } else {
            let s = core::str::from_utf8(&src[i..]).map_err(|_| EditError::SyntaxError)?;
            let ch = s.chars().next().ok_or(EditError::SyntaxError)?;
            if !(ch.is_alphabetic() || ch.is_numeric()) {
                break;
            }
            i += ch.len_utf8();
        }
    }
    Ok(Some(i))
}

#[inline]
const fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

pub(crate) fn parse_hcl_hex(src: &[u8], start: usize, count: usize) -> Result<char, EditError> {
    let slice = src
        .get(start..start + count)
        .ok_or(EditError::SyntaxError)?;
    let mut val = 0u32;
    for &b in slice {
        let d = hex_val(b).ok_or(EditError::SyntaxError)?;
        val = (val << 4) | u32::from(d);
    }
    char::from_u32(val).ok_or(EditError::SyntaxError)
}

/// Decodes a validated HCL2 double-quoted string token (`"..."`) into UTF-8.
///
/// Unescapes standard HCL2 escape sequences (`\n`, `\r`, `\t`, `\"`, `\\`, `\uXXXX`, `\UXXXXXXXX`)
/// and unescapes template escape sequences (`$${` -> `${`, `%%{` -> `%{`) when outside live
/// `${...}` / `%{...}` interpolations (keeping live template expressions verbatim).
pub fn decode_hcl_string(raw: &[u8]) -> Result<Cow<'_, str>, EditError> {
    if raw.len() < 2 || raw[0] != b'"' || raw[raw.len() - 1] != b'"' {
        return Err(EditError::SyntaxError);
    }
    let body = &raw[1..raw.len() - 1];
    if !body.contains(&b'\\') && !body.contains(&b'$') && !body.contains(&b'%') {
        return core::str::from_utf8(body)
            .map(Cow::Borrowed)
            .map_err(|_| EditError::SyntaxError);
    }
    let mut out = String::with_capacity(body.len());
    let mut i = 0;
    while i < body.len() {
        let b = body[i];
        match b {
            b'\\' => {
                let c = *body.get(i + 1).ok_or(EditError::SyntaxError)?;
                match c {
                    b'n' => {
                        out.push('\n');
                        i += 2;
                    }
                    b'r' => {
                        out.push('\r');
                        i += 2;
                    }
                    b't' => {
                        out.push('\t');
                        i += 2;
                    }
                    b'"' => {
                        out.push('"');
                        i += 2;
                    }
                    b'\\' => {
                        out.push('\\');
                        i += 2;
                    }
                    b'u' => {
                        out.push(parse_hcl_hex(body, i + 2, 4)?);
                        i += 6;
                    }
                    b'U' => {
                        out.push(parse_hcl_hex(body, i + 2, 8)?);
                        i += 10;
                    }
                    _ => return Err(EditError::SyntaxError),
                }
            }
            b'$' | b'%' => {
                if body.get(i + 1) == Some(&b) && body.get(i + 2) == Some(&b'{') {
                    // Escaped template opener `$${` -> `${`, `%%{` -> `%{`.
                    out.push(b as char);
                    out.push('{');
                    i += 3;
                } else if body.get(i + 1) == Some(&b'{') {
                    // Copy live template interpolation `${ ... }` or `%{ ... }` verbatim.
                    let end = find_template_close(body, i + 2)?;
                    let seg =
                        core::str::from_utf8(&body[i..end]).map_err(|_| EditError::SyntaxError)?;
                    out.push_str(seg);
                    i = end;
                } else {
                    out.push(b as char);
                    i += 1;
                }
            }
            _ if b < 0x80 => {
                out.push(b as char);
                i += 1;
            }
            _ => {
                let s = core::str::from_utf8(&body[i..]).map_err(|_| EditError::SyntaxError)?;
                let ch = s.chars().next().ok_or(EditError::SyntaxError)?;
                out.push(ch);
                i += ch.len_utf8();
            }
        }
    }
    Ok(Cow::Owned(out))
}

fn find_template_close(body: &[u8], start: usize) -> Result<usize, EditError> {
    let mut i = start;
    let mut depth = 1usize;
    while i < body.len() {
        match body[i] {
            b'{' => {
                depth += 1;
                i += 1;
            }
            b'}' => {
                depth -= 1;
                i += 1;
                if depth == 0 {
                    return Ok(i);
                }
            }
            b'"' => {
                i += 1;
                while i < body.len() {
                    if body[i] == b'\\' {
                        i = (i + 2).min(body.len());
                    } else if body[i] == b'"' {
                        i += 1;
                        break;
                    } else {
                        i += 1;
                    }
                }
            }
            _ => i += 1,
        }
    }
    Err(EditError::SyntaxError)
}

/// Decodes a validated HCL2 heredoc token (`<<EOF\n...\nEOF` or `<<-EOF\n...\n  EOF`) into its
/// evaluated UTF-8 string value, preserving literal backslashes and applying common-indent
/// stripping for `<<-` indented heredocs.
pub fn decode_hcl_heredoc(raw: &[u8]) -> Result<String, EditError> {
    if !raw.starts_with(b"<<") {
        return Err(EditError::SyntaxError);
    }
    let indented = raw.get(2) == Some(&b'-');
    let first_nl = raw
        .iter()
        .position(|&b| b == b'\n')
        .ok_or(EditError::SyntaxError)?;
    let body_start = first_nl + 1;
    // Strip closing marker line (everything after the last `\n` before the closing marker).
    let trimmed_end = if raw.ends_with(b"\r\n") {
        raw.len() - 2
    } else if raw.ends_with(b"\n") {
        raw.len() - 1
    } else {
        raw.len()
    };
    let last_nl = raw[..trimmed_end]
        .iter()
        .rposition(|&b| b == b'\n')
        .ok_or(EditError::SyntaxError)?;
    let body_end = if last_nl + 1 < body_start {
        body_start
    } else {
        last_nl + 1
    };
    let body_str =
        core::str::from_utf8(&raw[body_start..body_end]).map_err(|_| EditError::SyntaxError)?;
    if body_str.is_empty() {
        return Ok(String::new());
    }

    let min_indent = if indented {
        let mut min_sp = usize::MAX;
        for line in body_str.split('\n') {
            let line = line.strip_suffix('\r').unwrap_or(line);
            if line.is_empty() {
                continue;
            }
            let sp = line.bytes().take_while(|&b| b == b' ').count();
            if sp < line.len() {
                min_sp = min_sp.min(sp);
            }
        }
        if min_sp == usize::MAX { 0 } else { min_sp }
    } else {
        0
    };

    let mut out = String::with_capacity(body_str.len());
    let mut pos = 0;
    let bytes = body_str.as_bytes();
    while pos < bytes.len() {
        let nl_rel = bytes[pos..]
            .iter()
            .position(|&b| b == b'\n')
            .map_or(bytes.len() - pos, |p| p + 1);
        let line = &body_str[pos..pos + nl_rel];
        let strip = line
            .bytes()
            .take(min_indent)
            .take_while(|&b| b == b' ')
            .count();
        let rest = &line[strip..];
        // Normalize CRLF inside heredoc lines to LF while unescaping `$${`/`%%{`.
        let clean = rest.strip_suffix("\r\n").map_or(rest, |s| s);
        let had_crlf = rest.ends_with("\r\n");
        unescape_heredoc_line(clean, &mut out);
        if had_crlf {
            out.push('\n');
        }
        pos += nl_rel;
    }
    Ok(out)
}

fn unescape_heredoc_line(line: &str, out: &mut String) {
    let b = line.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if matches!(b[i], b'$' | b'%') && b.get(i + 1) == Some(&b[i]) && b.get(i + 2) == Some(&b'{')
        {
            out.push(b[i] as char);
            out.push('{');
            i += 3;
        } else {
            let ch = line[i..].chars().next().unwrap_or(' ');
            out.push(ch);
            i += ch.len_utf8();
        }
    }
}

/// Parses an HCL2 numeric literal (allowing leading zeros such as `08` or `-007`).
pub(crate) fn parse_hcl_number(raw: &[u8]) -> Result<HclNumber, EditError> {
    let s = core::str::from_utf8(raw).map_err(|_| EditError::SyntaxError)?;
    let is_float = s.contains(['.', 'e', 'E']);
    if !is_float && let Ok(v) = s.parse::<i64>() {
        return Ok(HclNumber::Int(v));
    }
    let f = s.parse::<f64>().map_err(|_| EditError::SyntaxError)?;
    Ok(HclNumber::Float(f))
}

/// Writes an HCL2 double-quoted string literal into `out`, escaping quotes, backslashes, controls,
/// and `${` / `%{` template sequences (as `$${` / `%%{`) so plain strings never accidentally
/// interpolate.
pub(crate) fn write_hcl_quoted_string(
    s: &[u8],
    ascii: bool,
    escape_templates: bool,
    out: &mut Vec<u8>,
) {
    out.push(b'"');
    let mut i = 0;
    while i < s.len() {
        let b = s[i];
        match b {
            b'"' => out.extend_from_slice(b"\\\""),
            b'\\' => out.extend_from_slice(b"\\\\"),
            b'\n' => out.extend_from_slice(b"\\n"),
            b'\r' => out.extend_from_slice(b"\\r"),
            b'\t' => out.extend_from_slice(b"\\t"),
            b'$' | b'%' if escape_templates && s.get(i + 1) == Some(&b'{') => {
                out.push(b);
                out.push(b);
            }
            0x00..=0x1F | 0x7F => write_hcl_unicode_escape(u32::from(b), out),
            0x20..=0x7E => out.push(b),
            _ => {
                if let Ok(tail) = core::str::from_utf8(&s[i..])
                    && let Some(ch) = tail.chars().next()
                {
                    if ascii {
                        write_hcl_unicode_escape(ch as u32, out);
                    } else {
                        out.extend_from_slice(&s[i..i + ch.len_utf8()]);
                    }
                    i += ch.len_utf8();
                    continue;
                }
                write_hcl_unicode_escape(u32::from(b), out);
            }
        }
        i += 1;
    }
    out.push(b'"');
}

fn write_hcl_unicode_escape(cp: u32, out: &mut Vec<u8>) {
    const H: &[u8; 16] = b"0123456789abcdef";
    let (prefix, n) = if cp <= 0xFFFF { (b'u', 4) } else { (b'U', 8) };
    out.push(b'\\');
    out.push(prefix);
    for shift in (0..n).rev() {
        out.push(H[((cp >> (shift * 4)) & 0xF) as usize]);
    }
}

/// Formats a primitive [`ValueSpec`] as an HCL2 CST token.
pub(crate) fn format_hcl_scalar(val: &ValueSpec) -> Result<(TK, u8, Vec<u8>), EditError> {
    match val {
        ValueSpec::Null => Ok((TK::NULL, 0, b"null".to_vec())),
        ValueSpec::Bool(b) => Ok((
            TK::BOOL,
            0,
            if *b {
                b"true".to_vec()
            } else {
                b"false".to_vec()
            },
        )),
        ValueSpec::Int(v) => {
            let mut out = Vec::new();
            write_i64_bytes(*v, &mut out);
            Ok((TK::NUMBER, 0, out))
        }
        ValueSpec::Float(f) => {
            if !f.is_finite() {
                return Err(EditError::UnspellableValue);
            }
            let mut out = Vec::new();
            write_f64_display_bytes(*f, &mut out);
            Ok((TK::NUMBER, 0, out))
        }
        ValueSpec::String(s) => {
            let mut out = Vec::new();
            write_hcl_quoted_string(s.as_bytes(), false, true, &mut out);
            Ok((TK::STRING, TF::DOUBLE_QUOTED, out))
        }
        _ => Err(EditError::InvalidTarget),
    }
}
