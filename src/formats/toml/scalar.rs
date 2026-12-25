//! TOML 1.0/1.1 lexical validation, scalar decoding (strings, numbers, RFC 3339 datetimes),
//! and style-preserving formatting helpers (`no_std + alloc`, `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use alloc::borrow::Cow;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::model::cst::TokenKind as TK;
use crate::model::cst::driver::ValueSpec;
use crate::model::cst::layout::EditError;
use crate::model::cst::tree::{CstToken, token_flags as TF};
use crate::model::facts::FactStyle;
use crate::model::write::{write_f64_display_bytes, write_i64_bytes};

use super::{TF_MULTILINE, TomlSpec};

/// Decoded TOML numeric literal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TomlNumber {
    /// Signed 64-bit integer with optional radix spelling hint.
    Int(i64, Option<FactStyle>),
    /// IEEE-754 64-bit floating-point value (including `inf`, `-inf`, `nan`).
    Float(f64),
}

/// Classification of a TOML RFC 3339 temporal literal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TomlDateTimeKind {
    /// Offset date-time (`1979-05-27T07:32:00-07:00` or `...Z`).
    OffsetDateTime,
    /// Local date-time without timezone offset (`1979-05-27T07:32:00`).
    LocalDateTime,
    /// Local calendar date (`1979-05-27`).
    LocalDate,
    /// Local wall-clock time (`07:32:00`).
    LocalTime,
}

/// Parsed TOML temporal literal with precomputed tape encoding fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TomlDateTime {
    /// Specific TOML temporal variant.
    pub kind: TomlDateTimeKind,
    /// Days since `1970-01-01` for `LocalDate`.
    pub days: i32,
    /// Ticks since `1970-01-01T00:00:00` (UTC for offset, local for local datetime).
    pub ticks: i64,
    /// Packed `Timestamp64` unit (`0=Sec, 1=Ms, 2=Us, 3=Ns`).
    pub unit: u8,
    /// Packed `Timestamp64` timezone indicator (`1` = offset/UTC, `0` = local).
    pub tz_id: u16,
}

/// Returns `true` if `b` is a valid TOML bare key byte (`A-Za-z0-9_-`).
#[inline]
#[must_use]
pub const fn is_bare_key_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
}

/// Returns `true` if `s` is a valid non-empty TOML bare key.
#[inline]
#[must_use]
pub fn is_valid_bare_key(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(is_bare_key_byte)
}

/// Returns `true` if `b` is a valid TOML value terminator byte.
#[inline]
#[must_use]
pub const fn is_value_terminator(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | b'#' | b',' | b']' | b'}')
}

/// Returns `true` if `b` is a permitted unescaped ASCII byte inside TOML comments/strings.
#[inline]
#[must_use]
pub const fn is_plain_toml_ascii(b: u8) -> bool {
    (b >= 0x20 && b != 0x7F) || b == b'\t'
}

#[inline]
pub(crate) const fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Validates a TOML comment body (excluding `#`), forbidding bare `\r` and ASCII controls
/// other than `\t`.
pub(crate) fn validate_comment_bytes(bytes: &[u8]) -> Result<(), EditError> {
    if core::str::from_utf8(bytes).is_err()
        || bytes.iter().any(|&b| b < 0x80 && !is_plain_toml_ascii(b))
    {
        return Err(EditError::SyntaxError);
    }
    Ok(())
}

fn step_utf8(src: &[u8], i: usize) -> Result<usize, EditError> {
    let s = core::str::from_utf8(&src[i..]).map_err(|_| EditError::SyntaxError)?;
    let ch = s.chars().next().ok_or(EditError::SyntaxError)?;
    Ok(i + ch.len_utf8())
}

/// Scans a TOML basic (`"..."`) or literal (`'...'`) single-line string starting at `src[start]`.
pub(crate) fn scan_single_line_string(
    src: &[u8],
    start: usize,
    literal: bool,
    spec: TomlSpec,
) -> Result<(usize, bool), EditError> {
    let quote = if literal { b'\'' } else { b'"' };
    let (mut i, mut escaped) = (start + 1, false);
    while i < src.len() {
        let b = src[i];
        if b == quote {
            return Ok((i + 1, escaped));
        }
        if b == b'\\' && !literal {
            escaped = true;
            i = scan_escape(src, i, spec)?;
        } else if b >= 0x80 {
            i = step_utf8(src, i)?;
        } else if is_plain_toml_ascii(b) {
            i += 1;
        } else {
            return Err(EditError::SyntaxError);
        }
    }
    Err(EditError::SyntaxError)
}

/// Scans a TOML multiline basic (`"""..."""`) or literal (`'''...'''`) string from `src[start]`.
pub(crate) fn scan_multiline_string(
    src: &[u8],
    start: usize,
    literal: bool,
    spec: TomlSpec,
) -> Result<(usize, bool), EditError> {
    let quote = if literal { b'\'' } else { b'"' };
    let (mut i, mut escaped) = (start + 3, false);
    while i < src.len() {
        let b = src[i];
        if b == quote {
            let mut run = 0;
            while i + run < src.len() && src[i + run] == quote {
                run += 1;
            }
            if run >= 3 {
                return if run > 5 {
                    Err(EditError::SyntaxError)
                } else {
                    Ok((i + run, escaped))
                };
            }
            i += run;
        } else if b == b'\\' && !literal {
            escaped = true;
            let mut j = i + 1;
            while j < src.len() && matches!(src[j], b' ' | b'\t') {
                j += 1;
            }
            if j < src.len() && matches!(src[j], b'\n' | b'\r') {
                i = j;
                while i < src.len() {
                    match src[i] {
                        b' ' | b'\t' | b'\n' => i += 1,
                        b'\r' if src.get(i + 1) == Some(&b'\n') => i += 2,
                        b'\r' => return Err(EditError::SyntaxError),
                        _ => break,
                    }
                }
            } else {
                i = scan_escape(src, i, spec)?;
            }
        } else if b == b'\n' {
            i += 1;
        } else if b == b'\r' {
            if src.get(i + 1) != Some(&b'\n') {
                return Err(EditError::SyntaxError);
            }
            i += 2;
        } else if b >= 0x80 {
            i = step_utf8(src, i)?;
        } else if is_plain_toml_ascii(b) {
            i += 1;
        } else {
            return Err(EditError::SyntaxError);
        }
    }
    Err(EditError::SyntaxError)
}

fn scan_escape(src: &[u8], i: usize, spec: TomlSpec) -> Result<usize, EditError> {
    let c = *src.get(i + 1).ok_or(EditError::SyntaxError)?;
    match c {
        b'b' | b't' | b'n' | b'f' | b'r' | b'"' | b'\\' => Ok(i + 2),
        b'e' if spec.is_v11() => Ok(i + 2),
        b'x' if spec.is_v11() => parse_hex_scalar(src, i + 2, 2).map(|_| i + 4),
        b'u' => parse_hex_scalar(src, i + 2, 4).map(|_| i + 6),
        b'U' => parse_hex_scalar(src, i + 2, 8).map(|_| i + 10),
        _ => Err(EditError::SyntaxError),
    }
}

fn parse_hex_scalar(src: &[u8], start: usize, count: usize) -> Result<char, EditError> {
    let slice = src
        .get(start..start + count)
        .ok_or(EditError::SyntaxError)?;
    let mut val = 0u32;
    for &b in slice {
        val = (val << 4) | u32::from(hex_val(b).ok_or(EditError::SyntaxError)?);
    }
    char::from_u32(val).ok_or(EditError::SyntaxError)
}

/// Decodes a validated TOML string literal token into UTF-8.
pub fn decode_toml_string(raw: &[u8], spec: TomlSpec) -> Result<Cow<'_, str>, EditError> {
    let (body, is_basic, multiline) =
        if raw.len() >= 6 && raw.starts_with(b"\"\"\"") && raw.ends_with(b"\"\"\"") {
            (strip_leading_eol(&raw[3..raw.len() - 3]), true, true)
        } else if raw.len() >= 6 && raw.starts_with(b"'''") && raw.ends_with(b"'''") {
            (strip_leading_eol(&raw[3..raw.len() - 3]), false, true)
        } else if raw.len() >= 2 && raw[0] == b'\'' && raw[raw.len() - 1] == b'\'' {
            (&raw[1..raw.len() - 1], false, false)
        } else if raw.len() >= 2 && raw[0] == b'"' && raw[raw.len() - 1] == b'"' {
            (&raw[1..raw.len() - 1], true, false)
        } else {
            return Err(EditError::SyntaxError);
        };
    if !is_basic || !body.contains(&b'\\') {
        return core::str::from_utf8(body)
            .map(Cow::Borrowed)
            .map_err(|_| EditError::SyntaxError);
    }
    let mut out = String::with_capacity(body.len());
    let mut i = 0;
    while i < body.len() {
        if body[i] == b'\\' {
            if multiline {
                let mut j = i + 1;
                while j < body.len() && matches!(body[j], b' ' | b'\t') {
                    j += 1;
                }
                if j < body.len() && matches!(body[j], b'\n' | b'\r') {
                    i = j;
                    while i < body.len() && matches!(body[i], b' ' | b'\t' | b'\n' | b'\r') {
                        i += 1;
                    }
                    continue;
                }
            }
            let (ch, next) = decode_escape(body, i, spec)?;
            out.push(ch);
            i = next;
        } else {
            let s = core::str::from_utf8(&body[i..]).map_err(|_| EditError::SyntaxError)?;
            let ch = s.chars().next().ok_or(EditError::SyntaxError)?;
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    Ok(Cow::Owned(out))
}

#[inline]
fn strip_leading_eol(b: &[u8]) -> &[u8] {
    b.strip_prefix(b"\r\n")
        .or_else(|| b.strip_prefix(b"\n"))
        .unwrap_or(b)
}

fn decode_escape(body: &[u8], i: usize, spec: TomlSpec) -> Result<(char, usize), EditError> {
    match *body.get(i + 1).ok_or(EditError::SyntaxError)? {
        b'b' => Ok(('\u{0008}', i + 2)),
        b't' => Ok(('\t', i + 2)),
        b'n' => Ok(('\n', i + 2)),
        b'f' => Ok(('\u{000C}', i + 2)),
        b'r' => Ok(('\r', i + 2)),
        b'"' => Ok(('"', i + 2)),
        b'\\' => Ok(('\\', i + 2)),
        b'e' if spec.is_v11() => Ok(('\u{001B}', i + 2)),
        b'x' if spec.is_v11() => Ok((parse_hex_scalar(body, i + 2, 2)?, i + 4)),
        b'u' => Ok((parse_hex_scalar(body, i + 2, 4)?, i + 6)),
        b'U' => Ok((parse_hex_scalar(body, i + 2, 8)?, i + 10)),
        _ => Err(EditError::SyntaxError),
    }
}

/// Decodes a TOML key token (bare key, single-quoted key, or double-quoted key).
pub fn decode_toml_key(raw: &[u8], spec: TomlSpec) -> Result<Cow<'_, str>, EditError> {
    match raw.first() {
        None => Err(EditError::SyntaxError),
        Some(b'"' | b'\'') => decode_toml_string(raw, spec),
        Some(_) => {
            let s = core::str::from_utf8(raw).map_err(|_| EditError::SyntaxError)?;
            is_valid_bare_key(s)
                .then_some(Cow::Borrowed(s))
                .ok_or(EditError::SyntaxError)
        }
    }
}

/// Validates and parses a TOML number literal (`i64` in dec/hex/oct/bin or `f64` incl. `inf`/`nan`).
pub fn parse_toml_number(raw: &[u8]) -> Result<TomlNumber, EditError> {
    let (sign, rest) = match raw.first() {
        Some(b'+') => (1i8, &raw[1..]),
        Some(b'-') => (-1i8, &raw[1..]),
        Some(_) => (0i8, raw),
        None => return Err(EditError::SyntaxError),
    };
    match rest {
        b"" => return Err(EditError::SyntaxError),
        b"inf" => {
            return Ok(TomlNumber::Float(if sign < 0 {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            }));
        }
        b"nan" => {
            return Ok(TomlNumber::Float(if sign < 0 {
                -f64::NAN
            } else {
                f64::NAN
            }));
        }
        _ => {}
    }
    if sign == 0 && rest.len() >= 2 && rest[0] == b'0' {
        let radix = match rest[1] {
            b'x' => Some((16u64, FactStyle::Hex)),
            b'o' => Some((8u64, FactStyle::Octal)),
            b'b' => Some((2u64, FactStyle::Binary)),
            _ => None,
        };
        if let Some((base, style)) = radix {
            let val = parse_radix_digits(&rest[2..], base)?;
            let iv = i64::try_from(val).map_err(|_| EditError::SyntaxError)?;
            return Ok(TomlNumber::Int(iv, Some(style)));
        }
    }
    if rest[0] == b'0' && rest.len() > 1 && !matches!(rest[1], b'.' | b'e' | b'E') {
        return Err(EditError::SyntaxError);
    }
    let mut i = scan_dec_group(rest, 0)?;
    if i == 0 {
        return Err(EditError::SyntaxError);
    }
    let (mut has_frac, mut has_exp) = (false, false);
    if i < rest.len() && rest[i] == b'.' {
        has_frac = true;
        i += 1;
        let fend = scan_dec_group(rest, i)?;
        if fend == i {
            return Err(EditError::SyntaxError);
        }
        i = fend;
    }
    if i < rest.len() && matches!(rest[i], b'e' | b'E') {
        has_exp = true;
        i += 1;
        if i < rest.len() && matches!(rest[i], b'+' | b'-') {
            i += 1;
        }
        let eend = scan_dec_group(rest, i)?;
        if eend == i {
            return Err(EditError::SyntaxError);
        }
        i = eend;
    }
    if i != rest.len() {
        return Err(EditError::SyntaxError);
    }
    if !has_frac && !has_exp {
        let val = parse_radix_digits(rest, 10)?;
        let iv = if sign < 0 {
            if val == (1u64 << 63) {
                i64::MIN
            } else if val < (1u64 << 63) {
                -(val as i64)
            } else {
                return Err(EditError::SyntaxError);
            }
        } else {
            i64::try_from(val).map_err(|_| EditError::SyntaxError)?
        };
        return Ok(TomlNumber::Int(iv, None));
    }
    let mut clean = String::with_capacity(raw.len());
    if sign < 0 {
        clean.push('-');
    }
    for &b in rest {
        if b != b'_' {
            clean.push(b as char);
        }
    }
    Ok(TomlNumber::Float(
        clean.parse::<f64>().map_err(|_| EditError::SyntaxError)?,
    ))
}

fn scan_dec_group(s: &[u8], start: usize) -> Result<usize, EditError> {
    let mut i = start;
    if !s.get(i).is_some_and(u8::is_ascii_digit) {
        return Ok(start);
    }
    i += 1;
    while i < s.len() {
        if s[i].is_ascii_digit() {
            i += 1;
        } else if s[i] == b'_' {
            if !s.get(i + 1).is_some_and(u8::is_ascii_digit) {
                return Err(EditError::SyntaxError);
            }
            i += 2;
        } else {
            break;
        }
    }
    Ok(i)
}

fn parse_radix_digits(digits: &[u8], base: u64) -> Result<u64, EditError> {
    if digits.is_empty() {
        return Err(EditError::SyntaxError);
    }
    let (mut val, mut prev_us) = (0u64, false);
    for (idx, &b) in digits.iter().enumerate() {
        if b == b'_' {
            if idx == 0 || idx + 1 == digits.len() || prev_us {
                return Err(EditError::SyntaxError);
            }
            prev_us = true;
            continue;
        }
        prev_us = false;
        let d = u64::from(hex_val(b).ok_or(EditError::SyntaxError)?);
        if d >= base {
            return Err(EditError::SyntaxError);
        }
        val = val
            .checked_mul(base)
            .and_then(|v| v.checked_add(d))
            .ok_or(EditError::SyntaxError)?;
    }
    Ok(val)
}

/// Howard Hinnant `days_from_civil` in pure `no_std`.
#[inline]
pub(crate) const fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let m = month as u64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + (day as u64) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + (doe as i64) - 719_468
}

#[inline]
const fn days_in_month(year: u32, month: u32) -> u32 {
    let leap = (year.is_multiple_of(4) && !year.is_multiple_of(100)) || year.is_multiple_of(400);
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if leap {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

fn parse_digits_u32(s: &[u8]) -> Option<u32> {
    let mut v = 0u32;
    for &b in s {
        if !b.is_ascii_digit() {
            return None;
        }
        v = v * 10 + u32::from(b - b'0');
    }
    Some(v)
}

/// Scans a TOML RFC 3339 date, time, or datetime starting at `src[start]`.
pub(crate) fn scan_toml_datetime(
    src: &[u8],
    start: usize,
    spec: TomlSpec,
) -> Result<(usize, TomlDateTime), EditError> {
    let rem = &src[start..];
    if rem.len() >= 5 && rem[2] == b':' {
        let (tlen, ..) = parse_time_prefix(rem, spec)?;
        let end = start + tlen;
        if end < src.len() && !is_value_terminator(src[end]) {
            return Err(EditError::SyntaxError);
        }
        return Ok((
            end,
            TomlDateTime {
                kind: TomlDateTimeKind::LocalTime,
                days: 0,
                ticks: 0,
                unit: 0,
                tz_id: 0,
            },
        ));
    }
    if rem.len() < 10 || rem[4] != b'-' || rem[7] != b'-' {
        return Err(EditError::SyntaxError);
    }
    let year = parse_digits_u32(&rem[0..4]).ok_or(EditError::SyntaxError)?;
    let month = parse_digits_u32(&rem[5..7]).ok_or(EditError::SyntaxError)?;
    let day = parse_digits_u32(&rem[8..10]).ok_or(EditError::SyntaxError)?;
    if !(1..=12).contains(&month) || day < 1 || day > days_in_month(year, month) {
        return Err(EditError::SyntaxError);
    }
    let days = days_from_civil(i64::from(year), month, day);
    let mut pos = 10;
    let has_time = matches!(rem.get(pos), Some(b'T' | b't'))
        || (rem.get(pos) == Some(&b' ') && rem.get(pos + 1).is_some_and(u8::is_ascii_digit));
    if !has_time {
        let end = start + pos;
        if end < src.len() && !is_value_terminator(src[end]) {
            return Err(EditError::SyntaxError);
        }
        return Ok((
            end,
            TomlDateTime {
                kind: TomlDateTimeKind::LocalDate,
                days: days as i32,
                ticks: 0,
                unit: 0,
                tz_id: 0,
            },
        ));
    }
    pos += 1;
    let (tlen, hour, min, sec, frac_ns, frac_digits) = parse_time_prefix(&rem[pos..], spec)?;
    pos += tlen;
    let mut offset_secs = None;
    match rem.get(pos) {
        Some(b'Z' | b'z') => {
            offset_secs = Some(0i64);
            pos += 1;
        }
        Some(&ob @ (b'+' | b'-')) => {
            if rem.len() < pos + 6 || rem[pos + 3] != b':' {
                return Err(EditError::SyntaxError);
            }
            let oh = parse_digits_u32(&rem[pos + 1..pos + 3]).ok_or(EditError::SyntaxError)?;
            let om = parse_digits_u32(&rem[pos + 4..pos + 6]).ok_or(EditError::SyntaxError)?;
            if oh > 23 || om > 59 {
                return Err(EditError::SyntaxError);
            }
            let mag = i64::from(oh) * 3600 + i64::from(om) * 60;
            offset_secs = Some(if ob == b'-' { -mag } else { mag });
            pos += 6;
        }
        _ => {}
    }
    let end = start + pos;
    if end < src.len() && !is_value_terminator(src[end]) {
        return Err(EditError::SyntaxError);
    }
    let wall_secs = i128::from(days) * 86_400
        + i128::from(hour) * 3600
        + i128::from(min) * 60
        + i128::from(sec);
    let (kind, total_secs, tz_id) = match offset_secs {
        Some(off) => (
            TomlDateTimeKind::OffsetDateTime,
            wall_secs - i128::from(off),
            1u16,
        ),
        None => (TomlDateTimeKind::LocalDateTime, wall_secs, 0u16),
    };
    let (ticks, unit) = encode_timestamp_ticks(total_secs, frac_ns, frac_digits);
    Ok((
        end,
        TomlDateTime {
            kind,
            days: days as i32,
            ticks,
            unit,
            tz_id,
        },
    ))
}

fn encode_timestamp_ticks(total_secs: i128, frac_ns: u32, frac_digits: usize) -> (i64, u8) {
    if (frac_digits == 0 || frac_ns == 0)
        && let Ok(s) = i64::try_from(total_secs)
    {
        return (s, 0);
    }
    if frac_digits <= 3
        && frac_ns.is_multiple_of(1_000_000)
        && let Ok(t) = i64::try_from(total_secs * 1_000 + i128::from(frac_ns / 1_000_000))
    {
        return (t, 1);
    }
    if frac_digits <= 6
        && frac_ns.is_multiple_of(1_000)
        && let Ok(t) = i64::try_from(total_secs * 1_000_000 + i128::from(frac_ns / 1_000))
    {
        return (t, 2);
    }
    if let Ok(t) = i64::try_from(total_secs * 1_000_000_000 + i128::from(frac_ns)) {
        return (t, 3);
    }
    let us = total_secs * 1_000_000 + i128::from(frac_ns / 1_000);
    (
        us.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64,
        2,
    )
}

fn parse_time_prefix(
    rem: &[u8],
    spec: TomlSpec,
) -> Result<(usize, u32, u32, u32, u32, usize), EditError> {
    if rem.len() < 5 || rem[2] != b':' {
        return Err(EditError::SyntaxError);
    }
    let hour = parse_digits_u32(&rem[0..2]).ok_or(EditError::SyntaxError)?;
    let min = parse_digits_u32(&rem[3..5]).ok_or(EditError::SyntaxError)?;
    if hour > 23 || min > 59 {
        return Err(EditError::SyntaxError);
    }
    let (mut pos, mut frac_ns, mut frac_digits) = (5, 0u32, 0usize);
    let sec = if rem.get(pos) == Some(&b':') {
        let s = rem
            .get(pos + 1..pos + 3)
            .and_then(parse_digits_u32)
            .filter(|&v| v <= 59)
            .ok_or(EditError::SyntaxError)?;
        pos += 3;
        if rem.get(pos) == Some(&b'.') {
            pos += 1;
            let (fstart, mut scale) = (pos, 100_000_000u32);
            while pos < rem.len() && rem[pos].is_ascii_digit() {
                if scale > 0 {
                    frac_ns += u32::from(rem[pos] - b'0') * scale;
                    scale /= 10;
                }
                pos += 1;
            }
            frac_digits = pos - fstart;
            if frac_digits == 0 {
                return Err(EditError::SyntaxError);
            }
        }
        s
    } else if spec.is_v11() {
        0
    } else {
        return Err(EditError::SyntaxError);
    };
    Ok((pos, hour, min, sec, frac_ns, frac_digits))
}

/// Parses an entire slice as a TOML RFC 3339 date, time, or datetime.
pub fn parse_toml_datetime(raw: &[u8], spec: TomlSpec) -> Result<TomlDateTime, EditError> {
    let (end, dt) = scan_toml_datetime(raw, 0, spec)?;
    (end == raw.len())
        .then_some(dt)
        .ok_or(EditError::SyntaxError)
}

#[inline]
pub(crate) fn looks_like_datetime(src: &[u8], start: usize) -> bool {
    let rem = &src[start..];
    (rem.len() >= 5
        && rem[2] == b':'
        && rem[0..2].iter().all(u8::is_ascii_digit)
        && rem[3..5].iter().all(u8::is_ascii_digit))
        || (rem.len() >= 10
            && rem[4] == b'-'
            && rem[7] == b'-'
            && rem[0..4].iter().all(u8::is_ascii_digit))
}

/// Formats a TOML basic double-quoted string into `out`.
pub(crate) fn write_toml_basic_string(s: &[u8], ascii: bool, out: &mut Vec<u8>) {
    out.push(b'"');
    let mut i = 0;
    while i < s.len() {
        match s[i] {
            b'"' => out.extend_from_slice(b"\\\""),
            b'\\' => out.extend_from_slice(b"\\\\"),
            0x08 => out.extend_from_slice(b"\\b"),
            b'\t' => out.extend_from_slice(b"\\t"),
            b'\n' => out.extend_from_slice(b"\\n"),
            0x0C => out.extend_from_slice(b"\\f"),
            b'\r' => out.extend_from_slice(b"\\r"),
            b @ (0x00..=0x1F | 0x7F) => write_unicode_escape(u32::from(b), out),
            b @ 0x20..=0x7E => out.push(b),
            b => {
                if let Ok(tail) = core::str::from_utf8(&s[i..])
                    && let Some(ch) = tail.chars().next()
                {
                    if ascii {
                        write_unicode_escape(ch as u32, out);
                    } else {
                        out.extend_from_slice(&s[i..i + ch.len_utf8()]);
                    }
                    i += ch.len_utf8();
                    continue;
                }
                write_unicode_escape(u32::from(b), out);
            }
        }
        i += 1;
    }
    out.push(b'"');
}

fn write_unicode_escape(cp: u32, out: &mut Vec<u8>) {
    const H: &[u8; 16] = b"0123456789ABCDEF";
    let (prefix, n) = if cp <= 0xFFFF { (b'u', 4) } else { (b'U', 8) };
    out.push(b'\\');
    out.push(prefix);
    for shift in (0..n).rev() {
        out.push(H[((cp >> (shift * 4)) & 0xF) as usize]);
    }
}

/// Formats a TOML key segment, emitting bare when valid or inheriting quoting style.
pub(crate) fn format_toml_key(
    key: &str,
    existing_tok: Option<&CstToken>,
    ascii: bool,
    out: &mut Vec<u8>,
) -> (TK, u8) {
    let want_single = existing_tok.is_some_and(|t| t.has_flag(TF::SINGLE_QUOTED));
    let want_double = existing_tok.is_some_and(|t| t.has_flag(TF::DOUBLE_QUOTED));
    if !want_single && !want_double && is_valid_bare_key(key) {
        out.extend_from_slice(key.as_bytes());
        return (TK::IDENT, 0);
    }
    if want_single && can_single_quote(key, ascii) {
        out.push(b'\'');
        out.extend_from_slice(key.as_bytes());
        out.push(b'\'');
        return (TK::STRING, TF::SINGLE_QUOTED);
    }
    if !want_double && is_valid_bare_key(key) {
        out.extend_from_slice(key.as_bytes());
        return (TK::IDENT, 0);
    }
    write_toml_basic_string(key.as_bytes(), ascii, out);
    (TK::STRING, TF::DOUBLE_QUOTED)
}

#[inline]
pub(crate) fn can_single_quote(s: &str, ascii: bool) -> bool {
    s.bytes().all(|b| {
        if b >= 0x80 {
            !ascii
        } else {
            b != b'\'' && is_plain_toml_ascii(b)
        }
    })
}

/// Formats a TOML `f64` value (always includes `.0` or exponent, or `inf`/`-inf`/`nan`).
pub(crate) fn write_toml_f64(f: f64, out: &mut Vec<u8>) {
    if f.is_nan() {
        out.extend_from_slice(b"nan");
    } else if f.is_infinite() {
        out.extend_from_slice(if f.is_sign_negative() {
            b"-inf"
        } else {
            b"inf"
        });
    } else {
        let start = out.len();
        write_f64_display_bytes(f, out);
        if !out[start..]
            .iter()
            .any(|&b| matches!(b, b'.' | b'e' | b'E'))
        {
            out.extend_from_slice(b".0");
        }
    }
}

/// Formats a primitive [`ValueSpec`] as a TOML CST token, inheriting quote/radix style.
pub(crate) fn format_toml_scalar(
    val: &ValueSpec,
    existing_tok: Option<&CstToken>,
    existing_bytes: Option<&[u8]>,
) -> Result<(TK, u8, Vec<u8>), EditError> {
    match val {
        ValueSpec::Null => Err(EditError::UnspellableValue),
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
            if *v >= 0
                && let Some(raw) = existing_bytes
            {
                if raw.starts_with(b"0x") {
                    let s = if raw[2..].iter().any(|b| matches!(b, b'A'..=b'F')) {
                        format!("0x{v:X}")
                    } else {
                        format!("0x{v:x}")
                    };
                    return Ok((TK::NUMBER, 0, s.into_bytes()));
                }
                if raw.starts_with(b"0o") {
                    return Ok((TK::NUMBER, 0, format!("0o{v:o}").into_bytes()));
                }
                if raw.starts_with(b"0b") {
                    return Ok((TK::NUMBER, 0, format!("0b{v:b}").into_bytes()));
                }
            }
            let mut out = Vec::new();
            write_i64_bytes(*v, &mut out);
            Ok((TK::NUMBER, 0, out))
        }
        ValueSpec::Float(f) => {
            let mut out = Vec::new();
            write_toml_f64(*f, &mut out);
            Ok((TK::NUMBER, 0, out))
        }
        ValueSpec::String(s) => {
            let mut out = Vec::new();
            if existing_tok
                .is_some_and(|t| t.has_flag(TF::SINGLE_QUOTED) && !t.has_flag(TF_MULTILINE))
                && can_single_quote(s, false)
            {
                out.push(b'\'');
                out.extend_from_slice(s.as_bytes());
                out.push(b'\'');
                return Ok((TK::STRING, TF::SINGLE_QUOTED, out));
            }
            write_toml_basic_string(s.as_bytes(), false, &mut out);
            Ok((TK::STRING, TF::DOUBLE_QUOTED, out))
        }
        _ => Err(EditError::InvalidTarget),
    }
}
