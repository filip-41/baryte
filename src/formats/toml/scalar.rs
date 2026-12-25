//! TOML 1.0/1.1 lexical validation, scalar decoding (strings, numbers, RFC 3339 datetimes),
//! and style-preserving formatting helpers (`no_std + alloc`, `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use alloc::borrow::Cow;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::model::cst::TokenKind as TK;
use crate::model::cst::driver::ValueSpec;
use crate::model::cst::layout::EditError as EE;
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

macro_rules! fns {
    ($($(#[$m:meta])* $vis:vis fn $name:ident ($($a:tt)*) $(-> $r:ty)? = $b:expr;)*) => {$(
        $(#[$m])* $vis fn $name ($($a)*) $(-> $r)? { $b }
    )*};
}

macro_rules! const_fns {
    ($($(#[$m:meta])* $vis:vis const fn $name:ident ($($a:tt)*) -> $r:ty = $b:expr;)*) => {$(
        $(#[$m])* $vis const fn $name ($($a)*) -> $r { $b }
    )*};
}

const_fns!(
    /// Returns `true` if `b` is a valid TOML bare key byte (`A-Za-z0-9_-`).
    #[inline] #[must_use] pub const fn is_bare_key_byte(b: u8) -> bool = b.is_ascii_alphanumeric() || b == b'_' || b == b'-';
    /// Returns `true` if `b` is a valid TOML value terminator byte.
    #[inline] #[must_use] pub const fn is_value_terminator(b: u8) -> bool = matches!(b, b' ' | b'\t' | b'\n' | b'\r' | b'#' | b',' | b']' | b'}');
    /// Returns `true` if `b` is a permitted unescaped ASCII byte inside TOML comments/strings.
    #[inline] #[must_use] pub const fn is_plain_toml_ascii(b: u8) -> bool = (b >= 0x20 && b != 0x7F) || b == b'\t';
    #[inline] const fn hex_val(b: u8) -> Option<u8> = match b { b'0'..=b'9' => Some(b - b'0'), b'a'..=b'f' => Some(b - b'a' + 10), b'A'..=b'F' => Some(b - b'A' + 10), _ => None };
    #[inline] const fn days_from_civil(year: i64, month: u32, day: u32) -> i64 = { let y = if month <= 2 { year - 1 } else { year }; let era = if y >= 0 { y } else { y - 399 } / 400; let (yoe, m) = ((y - era * 400) as u64, month as u64); let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + (day as u64) - 1; era * 146_097 + ((yoe * 365 + yoe / 4 - yoe / 100 + doy) as i64) - 719_468 };
    #[inline] const fn days_in_month(y: u32, m: u32) -> u32 = { let leap = (y.is_multiple_of(4) && !y.is_multiple_of(100)) || y.is_multiple_of(400); match m { 1 | 3 | 5 | 7 | 8 | 10 | 12 => 31, 4 | 6 | 9 | 11 => 30, 2 => 28 + leap as u32, _ => 0 } };
);

fns!(
    /// Returns `true` if `s` is a valid non-empty TOML bare key.
    #[inline] #[must_use] pub fn is_valid_bare_key(s: &str) -> bool = !s.is_empty() && s.bytes().all(is_bare_key_byte);
    /// Decodes one UTF-8 scalar value at `src[i..]` in O(1) time (inspecting at most 4 bytes).
    #[inline] pub(crate) fn next_utf8_char(src: &[u8], i: usize) -> Option<char> = match core::str::from_utf8(&src[i..(i + 4).min(src.len())]) { Ok(s) => s.chars().next(), Err(e) if e.valid_up_to() > 0 => core::str::from_utf8(&src[i..i + e.valid_up_to()]).ok()?.chars().next(), Err(_) => None };
    /// Validates a TOML comment body (excluding `#`), forbidding bare `\r` and ASCII controls != `\t`.
    pub(crate) fn validate_comment_bytes(b: &[u8]) -> Result<(), EE> = if core::str::from_utf8(b).is_err() || b.iter().any(|&x| x < 0x80 && !is_plain_toml_ascii(x)) { Err(EE::SyntaxError) } else { Ok(()) };
    /// Decodes a TOML key token (bare key, single-quoted key, or double-quoted key).
    pub fn decode_toml_key(raw: &[u8], spec: TomlSpec) -> Result<Cow<'_, str>, EE> = match raw.first() { None => Err(EE::SyntaxError), Some(b'"' | b'\'') => decode_toml_string(raw, spec), Some(_) => { let s = core::str::from_utf8(raw).map_err(|_| EE::SyntaxError)?; is_valid_bare_key(s).then_some(Cow::Borrowed(s)).ok_or(EE::SyntaxError) } };
    /// Parses an entire slice as a TOML RFC 3339 date, time, or datetime.
    pub fn parse_toml_datetime(raw: &[u8], spec: TomlSpec) -> Result<TomlDateTime, EE> = { let (end, dt) = scan_toml_datetime(raw, 0, spec)?; (end == raw.len()).then_some(dt).ok_or(EE::SyntaxError) };
    #[inline] pub(crate) fn looks_like_datetime(src: &[u8], s: usize) -> bool = { let r = &src[s..]; (r.len() >= 5 && r[2] == b':' && r[0..2].iter().all(u8::is_ascii_digit) && r[3..5].iter().all(u8::is_ascii_digit)) || (r.len() >= 10 && r[4] == b'-' && r[7] == b'-' && r[0..4].iter().all(u8::is_ascii_digit)) };
    #[inline] pub(crate) fn can_single_quote(s: &str, ascii: bool) -> bool = s.bytes().all(|b| if b >= 0x80 { !ascii } else { b != b'\'' && is_plain_toml_ascii(b) });
    fn parse_hex_scalar(src: &[u8], s: usize, n: usize) -> Result<char, EE> = { let mut v = 0u32; for &b in src.get(s..s + n).ok_or(EE::SyntaxError)? { v = (v << 4) | u32::from(hex_val(b).ok_or(EE::SyntaxError)?); } char::from_u32(v).ok_or(EE::SyntaxError) };
    fn parse_u32(s: &[u8]) -> Option<u32> = { let mut v = 0u32; for &b in s { if !b.is_ascii_digit() { return None; } v = v * 10 + u32::from(b - b'0'); } Some(v) };
    fn write_u_esc(cp: u32, out: &mut Vec<u8>) = { const H: &[u8; 16] = b"0123456789ABCDEF"; let (p, n) = if cp <= 0xFFFF { (b'u', 4) } else { (b'U', 8) }; out.extend_from_slice(&[b'\\', p]); for sh in (0..n).rev() { out.push(H[((cp >> (sh * 4)) & 0xF) as usize]); } };
    /// Formats a TOML `f64` value (always includes `.0` or exponent, or `inf`/`-inf`/`nan`).
    pub(crate) fn write_toml_f64(f: f64, out: &mut Vec<u8>) = if f.is_nan() { out.extend_from_slice(b"nan"); } else if f.is_infinite() { out.extend_from_slice(if f.is_sign_negative() { b"-inf" } else { b"inf" }); } else { let s = out.len(); write_f64_display_bytes(f, out); if !out[s..].iter().any(|&b| matches!(b, b'.' | b'e' | b'E')) { out.extend_from_slice(b".0"); } };
    /// Formats a TOML key segment, emitting bare when valid or inheriting quoting style.
    pub(crate) fn format_toml_key(key: &str, ex: Option<&CstToken>, ascii: bool, out: &mut Vec<u8>) -> (TK, u8) = {
        if ex.is_some_and(|t| t.has_flag(TF::SINGLE_QUOTED)) && can_single_quote(key, ascii) { out.push(b'\''); out.extend_from_slice(key.as_bytes()); out.push(b'\''); return (TK::STRING, TF::SINGLE_QUOTED); }
        if !ex.is_some_and(|t| t.has_flag(TF::DOUBLE_QUOTED)) && is_valid_bare_key(key) { out.extend_from_slice(key.as_bytes()); return (TK::IDENT, 0); }
        write_toml_basic_string(key.as_bytes(), ascii, out); (TK::STRING, TF::DOUBLE_QUOTED)
    };
);

/// Scans a TOML single-line or multiline basic/literal string starting at `src[start]`.
pub(crate) fn scan_toml_string(
    src: &[u8],
    start: usize,
    lit: bool,
    multi: bool,
    spec: TomlSpec,
) -> Result<usize, EE> {
    let q = if lit { b'\'' } else { b'"' };
    let mut i = start + if multi { 3 } else { 1 };
    while i < src.len() {
        let b = src[i];
        if b == q {
            if !multi {
                return Ok(i + 1);
            }
            let mut run = 0;
            while i + run < src.len() && src[i + run] == q {
                run += 1;
            }
            if run >= 3 {
                return (run <= 5).then_some(i + run).ok_or(EE::SyntaxError);
            }
            i += run;
        } else if b == b'\\' && !lit {
            i = if multi && let Some(n) = skip_le_bs(src, i, true)? {
                n
            } else {
                decode_esc(src, i, spec)?.1
            };
        } else if multi && b == b'\n' {
            i += 1;
        } else if multi && b == b'\r' {
            if src.get(i + 1) != Some(&b'\n') {
                return Err(EE::SyntaxError);
            }
            i += 2;
        } else if b >= 0x80 {
            i += next_utf8_char(src, i).ok_or(EE::SyntaxError)?.len_utf8();
        } else if is_plain_toml_ascii(b) {
            i += 1;
        } else {
            return Err(EE::SyntaxError);
        }
    }
    Err(EE::SyntaxError)
}

fn skip_le_bs(src: &[u8], i: usize, strict_cr: bool) -> Result<Option<usize>, EE> {
    let mut j = i + 1;
    while j < src.len() && matches!(src[j], b' ' | b'\t') {
        j += 1;
    }
    if !matches!(src.get(j), Some(b'\n' | b'\r')) {
        return Ok(None);
    }
    while j < src.len() {
        match src[j] {
            b' ' | b'\t' | b'\n' => j += 1,
            b'\r' if src.get(j + 1) == Some(&b'\n') => j += 2,
            b'\r' if strict_cr => return Err(EE::SyntaxError),
            b'\r' => j += 1,
            _ => break,
        }
    }
    Ok(Some(j))
}

fn decode_esc(body: &[u8], i: usize, spec: TomlSpec) -> Result<(char, usize), EE> {
    match *body.get(i + 1).ok_or(EE::SyntaxError)? {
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
        _ => Err(EE::SyntaxError),
    }
}

/// Decodes a validated TOML string literal token into UTF-8.
pub fn decode_toml_string(raw: &[u8], spec: TomlSpec) -> Result<Cow<'_, str>, EE> {
    fn strip_eol(b: &[u8]) -> &[u8] {
        b.strip_prefix(b"\r\n")
            .or_else(|| b.strip_prefix(b"\n"))
            .unwrap_or(b)
    }
    let (body, basic, multi) =
        if raw.len() >= 6 && raw.starts_with(b"\"\"\"") && raw.ends_with(b"\"\"\"") {
            (strip_eol(&raw[3..raw.len() - 3]), true, true)
        } else if raw.len() >= 6 && raw.starts_with(b"'''") && raw.ends_with(b"'''") {
            (strip_eol(&raw[3..raw.len() - 3]), false, true)
        } else if raw.len() >= 2 && raw[0] == b'\'' && raw[raw.len() - 1] == b'\'' {
            (&raw[1..raw.len() - 1], false, false)
        } else if raw.len() >= 2 && raw[0] == b'"' && raw[raw.len() - 1] == b'"' {
            (&raw[1..raw.len() - 1], true, false)
        } else {
            return Err(EE::SyntaxError);
        };
    let bs = core::str::from_utf8(body).map_err(|_| EE::SyntaxError)?;
    if !basic || !body.contains(&b'\\') {
        return Ok(Cow::Borrowed(bs));
    }
    let (mut out, mut i) = (String::with_capacity(body.len()), 0);
    while i < body.len() {
        if body[i] == b'\\' {
            if multi && let Some(n) = skip_le_bs(body, i, false)? {
                i = n;
                continue;
            }
            let (ch, n) = decode_esc(body, i, spec)?;
            out.push(ch);
            i = n;
        } else {
            let n = body[i..]
                .iter()
                .position(|&b| b == b'\\')
                .map_or(body.len(), |r| i + r);
            out.push_str(&bs[i..n]);
            i = n;
        }
    }
    Ok(Cow::Owned(out))
}

/// Validates and parses a TOML number literal (`i64` in dec/hex/oct/bin or `f64` incl. `inf`/`nan`).
pub fn parse_toml_number(raw: &[u8]) -> Result<TomlNumber, EE> {
    let (sign, rest) = match raw.first() {
        Some(b'+') => (1i8, &raw[1..]),
        Some(b'-') => (-1i8, &raw[1..]),
        Some(_) => (0i8, raw),
        None => return Err(EE::SyntaxError),
    };
    match rest {
        b"" => return Err(EE::SyntaxError),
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
    if sign == 0
        && rest.len() >= 2
        && rest[0] == b'0'
        && let Some((base, st)) = match rest[1] {
            b'x' => Some((16, FactStyle::Hex)),
            b'o' => Some((8, FactStyle::Octal)),
            b'b' => Some((2, FactStyle::Binary)),
            _ => None,
        }
    {
        return Ok(TomlNumber::Int(
            i64::try_from(parse_radix(&rest[2..], base)?).map_err(|_| EE::SyntaxError)?,
            Some(st),
        ));
    }
    if rest[0] == b'0' && rest.len() > 1 && !matches!(rest[1], b'.' | b'e' | b'E') {
        return Err(EE::SyntaxError);
    }
    let mut i = scan_dec(rest, 0)?;
    if i == 0 {
        return Err(EE::SyntaxError);
    }
    let (mut frac, mut exp) = (false, false);
    if i < rest.len() && rest[i] == b'.' {
        frac = true;
        i += 1;
        let e = scan_dec(rest, i)?;
        if e == i {
            return Err(EE::SyntaxError);
        }
        i = e;
    }
    if i < rest.len() && matches!(rest[i], b'e' | b'E') {
        exp = true;
        i += 1 + usize::from(matches!(rest.get(i + 1), Some(b'+' | b'-')));
        let e = scan_dec(rest, i)?;
        if e == i {
            return Err(EE::SyntaxError);
        }
        i = e;
    }
    if i != rest.len() {
        return Err(EE::SyntaxError);
    }
    if !frac && !exp {
        let v = parse_radix(rest, 10)?;
        let iv = if sign < 0 {
            if v == (1u64 << 63) {
                i64::MIN
            } else if v < (1u64 << 63) {
                -(v as i64)
            } else {
                return Err(EE::SyntaxError);
            }
        } else {
            i64::try_from(v).map_err(|_| EE::SyntaxError)?
        };
        return Ok(TomlNumber::Int(iv, None));
    }
    if !raw.contains(&b'_') {
        let s = core::str::from_utf8(raw).map_err(|_| EE::SyntaxError)?;
        return Ok(TomlNumber::Float(
            s.parse::<f64>().map_err(|_| EE::SyntaxError)?,
        ));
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
        clean.parse::<f64>().map_err(|_| EE::SyntaxError)?,
    ))
}

fn scan_dec(s: &[u8], start: usize) -> Result<usize, EE> {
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
                return Err(EE::SyntaxError);
            }
            i += 2;
        } else {
            break;
        }
    }
    Ok(i)
}

fn parse_radix(digits: &[u8], base: u64) -> Result<u64, EE> {
    if digits.is_empty() {
        return Err(EE::SyntaxError);
    }
    let (mut val, mut prev) = (0u64, false);
    for (idx, &b) in digits.iter().enumerate() {
        if b == b'_' {
            if idx == 0 || idx + 1 == digits.len() || prev {
                return Err(EE::SyntaxError);
            }
            prev = true;
            continue;
        }
        prev = false;
        let d = u64::from(hex_val(b).ok_or(EE::SyntaxError)?);
        if d >= base {
            return Err(EE::SyntaxError);
        }
        val = val
            .checked_mul(base)
            .and_then(|v| v.checked_add(d))
            .ok_or(EE::SyntaxError)?;
    }
    Ok(val)
}

/// Scans a TOML RFC 3339 date, time, or datetime starting at `src[start]`.
pub(crate) fn scan_toml_datetime(
    src: &[u8],
    start: usize,
    spec: TomlSpec,
) -> Result<(usize, TomlDateTime), EE> {
    let rem = &src[start..];
    let term = |e: usize| {
        (e >= src.len() || is_value_terminator(src[e]))
            .then_some(())
            .ok_or(EE::SyntaxError)
    };
    if rem.len() >= 5 && rem[2] == b':' {
        let e = start + parse_time(rem, spec)?.0;
        term(e)?;
        return Ok((
            e,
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
        return Err(EE::SyntaxError);
    }
    let (y, mo, d) = (
        parse_u32(&rem[0..4]).ok_or(EE::SyntaxError)?,
        parse_u32(&rem[5..7]).ok_or(EE::SyntaxError)?,
        parse_u32(&rem[8..10]).ok_or(EE::SyntaxError)?,
    );
    if !(1..=12).contains(&mo) || d < 1 || d > days_in_month(y, mo) {
        return Err(EE::SyntaxError);
    }
    let days = days_from_civil(i64::from(y), mo, d);
    let mut pos = 10;
    let has_t = matches!(rem.get(pos), Some(b'T' | b't'))
        || (rem.get(pos) == Some(&b' ') && rem.get(pos + 1).is_some_and(u8::is_ascii_digit));
    if !has_t {
        term(start + pos)?;
        return Ok((
            start + pos,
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
    let (tl, h, mi, s, ns, digs) = parse_time(&rem[pos..], spec)?;
    pos += tl;
    let off = match rem.get(pos) {
        Some(b'Z' | b'z') => {
            pos += 1;
            Some(0i64)
        }
        Some(&ob @ (b'+' | b'-')) => {
            if rem.len() < pos + 6 || rem[pos + 3] != b':' {
                return Err(EE::SyntaxError);
            }
            let (oh, om) = (
                parse_u32(&rem[pos + 1..pos + 3]).ok_or(EE::SyntaxError)?,
                parse_u32(&rem[pos + 4..pos + 6]).ok_or(EE::SyntaxError)?,
            );
            if oh > 23 || om > 59 {
                return Err(EE::SyntaxError);
            }
            pos += 6;
            let mag = i64::from(oh) * 3600 + i64::from(om) * 60;
            Some(if ob == b'-' { -mag } else { mag })
        }
        _ => None,
    };
    term(start + pos)?;
    let wall =
        i128::from(days) * 86_400 + i128::from(h) * 3600 + i128::from(mi) * 60 + i128::from(s);
    let (kind, secs, tz_id) = match off {
        Some(o) => (TomlDateTimeKind::OffsetDateTime, wall - i128::from(o), 1),
        None => (TomlDateTimeKind::LocalDateTime, wall, 0),
    };
    let (ticks, unit) = if (digs == 0 || ns == 0)
        && let Ok(v) = i64::try_from(secs)
    {
        (v, 0)
    } else if digs <= 3
        && ns.is_multiple_of(1_000_000)
        && let Ok(v) = i64::try_from(secs * 1_000 + i128::from(ns / 1_000_000))
    {
        (v, 1)
    } else if digs <= 6
        && ns.is_multiple_of(1_000)
        && let Ok(v) = i64::try_from(secs * 1_000_000 + i128::from(ns / 1_000))
    {
        (v, 2)
    } else if let Ok(v) = i64::try_from(secs * 1_000_000_000 + i128::from(ns)) {
        (v, 3)
    } else {
        (
            (secs * 1_000_000 + i128::from(ns / 1_000))
                .clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64,
            2,
        )
    };
    Ok((
        start + pos,
        TomlDateTime {
            kind,
            days: days as i32,
            ticks,
            unit,
            tz_id,
        },
    ))
}

fn parse_time(rem: &[u8], spec: TomlSpec) -> Result<(usize, u32, u32, u32, u32, usize), EE> {
    if rem.len() < 5 || rem[2] != b':' {
        return Err(EE::SyntaxError);
    }
    let (h, mi) = (
        parse_u32(&rem[0..2]).ok_or(EE::SyntaxError)?,
        parse_u32(&rem[3..5]).ok_or(EE::SyntaxError)?,
    );
    if h > 23 || mi > 59 {
        return Err(EE::SyntaxError);
    }
    let (mut pos, mut ns, mut digs) = (5, 0u32, 0usize);
    let s = if rem.get(pos) == Some(&b':') {
        let sv = rem
            .get(pos + 1..pos + 3)
            .and_then(parse_u32)
            .filter(|&v| v <= 59)
            .ok_or(EE::SyntaxError)?;
        pos += 3;
        if rem.get(pos) == Some(&b'.') {
            pos += 1;
            let (fs, mut sc) = (pos, 100_000_000u32);
            while pos < rem.len() && rem[pos].is_ascii_digit() {
                if sc > 0 {
                    ns += u32::from(rem[pos] - b'0') * sc;
                    sc /= 10;
                }
                pos += 1;
            }
            digs = pos - fs;
            if digs == 0 {
                return Err(EE::SyntaxError);
            }
        }
        sv
    } else if spec.is_v11() {
        0
    } else {
        return Err(EE::SyntaxError);
    };
    Ok((pos, h, mi, s, ns, digs))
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
            b @ (0x00..=0x1F | 0x7F) => write_u_esc(u32::from(b), out),
            b @ 0x20..=0x7E => out.push(b),
            b => {
                if let Some(ch) = next_utf8_char(s, i) {
                    if ascii {
                        write_u_esc(ch as u32, out);
                    } else {
                        out.extend_from_slice(&s[i..i + ch.len_utf8()]);
                    }
                    i += ch.len_utf8();
                    continue;
                }
                write_u_esc(u32::from(b), out);
            }
        }
        i += 1;
    }
    out.push(b'"');
}

/// Formats a primitive [`ValueSpec`] as a TOML CST token, inheriting quote/radix style.
pub(crate) fn format_toml_scalar(
    val: &ValueSpec,
    ex: Option<&CstToken>,
    ex_b: Option<&[u8]>,
) -> Result<(TK, u8, Vec<u8>), EE> {
    let mut out = Vec::new();
    match val {
        ValueSpec::Null => Err(EE::UnspellableValue),
        ValueSpec::Bool(b) => Ok((
            TK::BOOL,
            0,
            if *b {
                b"true".as_slice()
            } else {
                b"false".as_slice()
            }
            .to_vec(),
        )),
        ValueSpec::Int(v) => {
            if *v >= 0
                && let Some(raw) = ex_b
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
            write_i64_bytes(*v, &mut out);
            Ok((TK::NUMBER, 0, out))
        }
        ValueSpec::Float(f) => {
            write_toml_f64(*f, &mut out);
            Ok((TK::NUMBER, 0, out))
        }
        ValueSpec::String(s) => {
            if ex.is_some_and(|t| t.has_flag(TF::SINGLE_QUOTED) && !t.has_flag(TF_MULTILINE))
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
        _ => Err(EE::InvalidTarget),
    }
}
