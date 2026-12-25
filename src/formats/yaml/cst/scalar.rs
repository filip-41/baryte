//! YAML 1.2 scalar decoders (plain, single-quoted, double-quoted, literal `|`, folded `>`),
//! Core Schema resolution, resolved-key comparison, and `Yaml11Safe` / `Yaml12Strict` quoting.

#![forbid(unsafe_code)]

use alloc::borrow::Cow;
use alloc::vec::Vec;

use super::is_flow_indicator;
use crate::model::cst::TokenKind;
use crate::model::cst::helpers::{
    canonical_decimal, eol_len, format_int_with_radix, radix_to_decimal,
};
use crate::model::cst::layout::EditError;
use crate::model::cst::tree::token_flags;
use crate::model::hex_nibble;

const MAX_RADIX_INT_DIGITS: usize = 128;

/// YAML scalar spelling style.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum YamlScalarStyle {
    /// Unquoted plain scalar.
    Plain,
    /// Single-quoted scalar (`'...'`).
    Single,
    /// Double-quoted scalar (`"..."`).
    Double,
    /// Literal block scalar (`|`).
    Literal,
    /// Folded block scalar (`>`).
    Folded,
}

/// String quoting policy used when emitting YAML string scalars.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum QuotingPolicy {
    /// Quotes YAML 1.1 boolean/octal/sexagesimal/timestamp traps plus YAML 1.2 hazards.
    #[default]
    Yaml11Safe,
    /// Quotes only strings that are invalid plain scalars or resolve to non-strings under YAML 1.2.
    Yaml12Strict,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum YamlNumStyle {
    Decimal,
    Hex,
    Octal,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum YamlScalarValue<'a> {
    Null,
    Bool(bool),
    Int(Cow<'a, [u8]>, YamlNumStyle),
    Float(Cow<'a, [u8]>),
    NonFinite(f64),
    String(Cow<'a, [u8]>),
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum ResolvedKey<'a> {
    Null,
    Bool(bool),
    Int(Cow<'a, [u8]>),
    Float(Cow<'a, [u8]>),
    String(Cow<'a, [u8]>),
    Complex(Vec<u8>),
}

impl<'a> ResolvedKey<'a> {
    #[must_use]
    pub(crate) fn from_scalar(val: &YamlScalarValue<'a>) -> Self {
        match val {
            YamlScalarValue::Null => Self::Null,
            YamlScalarValue::Bool(b) => Self::Bool(*b),
            YamlScalarValue::Int(d, _) => Self::Int(d.clone()),
            YamlScalarValue::Float(d) => Self::Float(Cow::Owned(canonical_float_key(d))),
            YamlScalarValue::NonFinite(f) if f.is_nan() => Self::Float(Cow::Borrowed(b"nan")),
            YamlScalarValue::NonFinite(f) if f.is_sign_negative() => {
                Self::Float(Cow::Borrowed(b"-inf"))
            }
            YamlScalarValue::NonFinite(_) => Self::Float(Cow::Borrowed(b"inf")),
            YamlScalarValue::String(s) => Self::String(s.clone()),
        }
    }
}

/// Decoded YAML scalar text together with an optional block-scalar header comment range.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedBlockScalar {
    /// Decoded UTF-8 scalar bytes.
    pub bytes: Vec<u8>,
    /// Byte range `(lo, hi)` of an inline `# comment` on the `|` / `>` header line, if present.
    pub header_comment: Option<(usize, usize)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Chomping {
    Clip,
    Strip,
    Keep,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct BlockScalarHeader {
    pub is_folded: bool,
    pub explicit_indent: Option<usize>,
    pub chomp: Chomping,
    pub body_start: usize,
    pub header_comment: Option<(usize, usize)>,
}

#[inline]
#[must_use]
pub(crate) fn decode_plain_scalar_cow(raw: &[u8]) -> Cow<'_, [u8]> {
    if !raw.iter().any(|&b| b == b'\n' || b == b'\r') {
        return Cow::Borrowed(raw);
    }
    let (mut out, mut i) = (Vec::with_capacity(raw.len()), 0);
    while i < raw.len() {
        if matches!(raw[i], b'\n' | b'\r') {
            fold_break_at(raw, &mut i, &mut out, 0);
        } else {
            out.push(raw[i]);
            i += 1;
        }
    }
    while matches!(out.last(), Some(b' ' | b'\t')) {
        out.pop();
    }
    Cow::Owned(out)
}

pub(crate) fn decode_single_quoted_cow(raw: &[u8]) -> Result<Cow<'_, [u8]>, EditError> {
    let inner = raw
        .strip_prefix(b"'")
        .and_then(|s| s.strip_suffix(b"'"))
        .ok_or(EditError::SyntaxError)?;
    if !inner.iter().any(|&b| matches!(b, b'\'' | b'\n' | b'\r')) {
        return Ok(Cow::Borrowed(inner));
    }
    let (mut out, mut i) = (Vec::with_capacity(inner.len()), 0);
    while i < inner.len() {
        match inner[i] {
            b'\'' if inner.get(i + 1) == Some(&b'\'') => {
                out.push(b'\'');
                i += 2;
            }
            b'\'' => return Err(EditError::SyntaxError),
            b'\n' | b'\r' => fold_break_at(inner, &mut i, &mut out, 0),
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    Ok(Cow::Owned(out))
}

/// Decodes a YAML 1.2 single-quoted scalar (`'...'`, unescaping `''` -> `'` and folding lines).
pub fn decode_single_quoted(raw: &[u8]) -> Result<Vec<u8>, EditError> {
    decode_single_quoted_cow(raw).map(Cow::into_owned)
}

pub(crate) fn decode_double_quoted_cow(raw: &[u8]) -> Result<Cow<'_, [u8]>, EditError> {
    let inner = raw
        .strip_prefix(b"\"")
        .and_then(|s| s.strip_suffix(b"\""))
        .ok_or(EditError::SyntaxError)?;
    if !inner.iter().any(|&b| matches!(b, b'\\' | b'\n' | b'\r')) {
        return Ok(Cow::Borrowed(inner));
    }
    let (mut out, mut i, mut escaped_end, mut cbuf) =
        (Vec::with_capacity(inner.len()), 0, 0usize, [0u8; 4]);
    while i < inner.len() {
        match inner[i] {
            b'\\' => {
                i += 1;
                let esc = *inner.get(i).ok_or(EditError::SyntaxError)?;
                i += 1;
                match esc {
                    b'0' | b'a' | b'b' | b't' | b'\t' | b'n' | b'v' | b'f' | b'r' | b'e' => out
                        .push(match esc {
                            b'0' => 0x00,
                            b'a' => 0x07,
                            b'b' => 0x08,
                            b't' | b'\t' => 0x09,
                            b'n' => 0x0A,
                            b'v' => 0x0B,
                            b'f' => 0x0C,
                            b'r' => 0x0D,
                            _ => 0x1B,
                        }),
                    b' ' | b'"' | b'/' | b'\\' => out.push(esc),
                    b'N' | b'_' | b'L' | b'P' => {
                        let ch = match esc {
                            b'N' => '\u{0085}',
                            b'_' => '\u{00A0}',
                            b'L' => '\u{2028}',
                            _ => '\u{2029}',
                        };
                        out.extend_from_slice(ch.encode_utf8(&mut cbuf).as_bytes());
                    }
                    b'x' | b'u' | b'U' => {
                        let digits = match esc {
                            b'x' => 2,
                            b'u' => 4,
                            _ => 8,
                        };
                        let ch = char::from_u32(parse_hex_exact(inner, i, digits)?)
                            .ok_or(EditError::SyntaxError)?;
                        out.extend_from_slice(ch.encode_utf8(&mut cbuf).as_bytes());
                        i += digits;
                    }
                    b'\r' | b'\n' => {
                        if esc == b'\r' && inner.get(i) == Some(&b'\n') {
                            i += 1;
                        }
                        while i < inner.len() && matches!(inner[i], b' ' | b'\t') {
                            i += 1;
                        }
                    }
                    _ => return Err(EditError::SyntaxError),
                }
                escaped_end = out.len();
            }
            b'\n' | b'\r' => fold_break_at(inner, &mut i, &mut out, escaped_end),
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    Ok(Cow::Owned(out))
}

/// Decodes a YAML 1.2 double-quoted scalar (`"..."`).
pub fn decode_double_quoted(raw: &[u8]) -> Result<Vec<u8>, EditError> {
    decode_double_quoted_cow(raw).map(Cow::into_owned)
}

pub(super) fn parse_block_scalar_header(raw: &[u8]) -> Result<BlockScalarHeader, EditError> {
    let is_folded = match raw.first().copied() {
        Some(b'|') => false,
        Some(b'>') => true,
        _ => return Err(EditError::SyntaxError),
    };
    let (mut i, mut explicit_indent, mut chomp) = (1usize, None, None);
    while i < raw.len() {
        match raw[i] {
            b'1'..=b'9' if explicit_indent.is_none() => {
                explicit_indent = Some((raw[i] - b'0') as usize)
            }
            b'-' if chomp.is_none() => chomp = Some(Chomping::Strip),
            b'+' if chomp.is_none() => chomp = Some(Chomping::Keep),
            b' ' | b'\t' | b'\r' | b'\n' => break,
            _ => return Err(EditError::SyntaxError),
        }
        i += 1;
    }
    let ws_start = i;
    while i < raw.len() && matches!(raw[i], b' ' | b'\t') {
        i += 1;
    }
    let header_comment = if raw.get(i) == Some(&b'#') {
        if i == ws_start {
            return Err(EditError::SyntaxError);
        }
        let c_start = i;
        while i < raw.len() && !matches!(raw[i], b'\r' | b'\n') {
            i += 1;
        }
        Some((c_start, i))
    } else {
        None
    };
    let body_start = match raw.get(i) {
        None => i,
        Some(b'\r' | b'\n') => i + eol_len(raw, i),
        _ => return Err(EditError::SyntaxError),
    };
    Ok(BlockScalarHeader {
        is_folded,
        explicit_indent,
        chomp: chomp.unwrap_or(Chomping::Clip),
        body_start,
        header_comment,
    })
}

/// Decodes a YAML 1.2 literal (`|`) or folded (`>`) block scalar.
pub fn decode_block_scalar(
    raw: &[u8],
    parent_indent: usize,
) -> Result<DecodedBlockScalar, EditError> {
    let hdr = parse_block_scalar_header(raw)?;
    let body = &raw[hdr.body_start..];
    if body.is_empty() {
        return Ok(DecodedBlockScalar {
            bytes: Vec::new(),
            header_comment: hdr.header_comment,
        });
    }
    let (mut lines, mut pos) = (Vec::new(), 0);
    while pos < body.len() {
        let rel = body[pos..]
            .iter()
            .position(|&b| matches!(b, b'\n' | b'\r'))
            .unwrap_or(body.len() - pos);
        lines.push(&body[pos..pos + rel]);
        pos += rel;
        if pos < body.len() {
            pos += eol_len(body, pos);
        }
    }
    let lead_sp = |l: &[u8]| l.iter().take_while(|&&b| b == b' ').count();
    let content_indent = hdr.explicit_indent.map_or_else(
        || {
            let mut max_empty = 0;
            for &l in &lines {
                let sp = lead_sp(l);
                if sp < l.len() {
                    return sp;
                }
                max_empty = max_empty.max(sp);
            }
            max_empty
        },
        |m| parent_indent + m,
    );
    let mut last_content = lines.len();
    while last_content > 0 {
        let l = lines[last_content - 1];
        let sp = lead_sp(l);
        if sp == l.len() && sp <= content_indent {
            last_content -= 1;
        } else {
            break;
        }
    }
    let (trailing_empty, content_lines) = (lines.len() - last_content, &lines[..last_content]);
    let mut out = Vec::with_capacity(body.len());
    if content_lines.is_empty() {
        if hdr.chomp == Chomping::Keep {
            out.resize(trailing_empty, b'\n');
        }
        return Ok(DecodedBlockScalar {
            bytes: out,
            header_comment: hdr.header_comment,
        });
    }
    if !hdr.is_folded {
        for (idx, &l) in content_lines.iter().enumerate() {
            if idx > 0 {
                out.push(b'\n');
            }
            out.extend_from_slice(&l[lead_sp(l).min(content_indent)..]);
        }
    } else {
        let (mut prev_more, mut empty_run, mut had_any) = (false, 0usize, false);
        for &l in content_lines {
            let sp = lead_sp(l);
            if sp == l.len() && sp <= content_indent {
                empty_run += 1;
                continue;
            }
            let stripped = &l[sp.min(content_indent)..];
            let more = matches!(stripped.first(), Some(b' ' | b'\t'));
            if !had_any {
                out.resize(out.len() + empty_run, b'\n');
            } else if prev_more || more || empty_run > 0 {
                out.resize(
                    out.len() + empty_run + usize::from(prev_more || more),
                    b'\n',
                );
            } else {
                out.push(b' ');
            }
            out.extend_from_slice(stripped);
            (had_any, prev_more, empty_run) = (true, more, 0);
        }
    }
    let last_had_nl = trailing_empty > 0 || matches!(body.last(), Some(b'\n' | b'\r'));
    match hdr.chomp {
        Chomping::Clip if last_had_nl => out.push(b'\n'),
        Chomping::Keep if last_had_nl => out.resize(out.len() + 1 + trailing_empty, b'\n'),
        _ => {}
    }
    Ok(DecodedBlockScalar {
        bytes: out,
        header_comment: hdr.header_comment,
    })
}

enum NumClass<'a> {
    NonFinite(f64),
    DecInt(bool, &'a [u8], bool),
    RadixInt(&'a [u8], u32, YamlNumStyle),
    Float(bool, &'a [u8], Option<&'a [u8]>, Option<&'a [u8]>, bool),
}

#[inline]
fn classify_core_num(s: &[u8]) -> Option<NumClass<'_>> {
    match s {
        b".inf" | b".Inf" | b".INF" | b"+.inf" | b"+.Inf" | b"+.INF" => {
            return Some(NumClass::NonFinite(f64::INFINITY));
        }
        b"-.inf" | b"-.Inf" | b"-.INF" => return Some(NumClass::NonFinite(f64::NEG_INFINITY)),
        b".nan" | b".NaN" | b".NAN" => return Some(NumClass::NonFinite(f64::NAN)),
        _ => {}
    }
    if let Some((digits, base, style)) = s
        .strip_prefix(b"0o")
        .map(|d| (d, 8, YamlNumStyle::Octal))
        .or_else(|| s.strip_prefix(b"0x").map(|d| (d, 16, YamlNumStyle::Hex)))
    {
        let trimmed = trim_leading_zeros(digits);
        let ok = !digits.is_empty()
            && trimmed.len() <= MAX_RADIX_INT_DIGITS
            && digits.iter().all(|&b| {
                if base == 8 {
                    matches!(b, b'0'..=b'7')
                } else {
                    b.is_ascii_hexdigit()
                }
            });
        return ok.then_some(NumClass::RadixInt(trimmed, base, style));
    }
    let (neg, body) = match *s.first()? {
        b'-' => (true, &s[1..]),
        b'+' => (false, &s[1..]),
        _ => (false, s),
    };
    if body.is_empty() {
        return None;
    }
    if body.iter().all(u8::is_ascii_digit) {
        let canonical =
            !s.starts_with(b"+") && (body.len() == 1 || body[0] != b'0') && !(neg && body == b"0");
        return Some(NumClass::DecInt(neg, body, canonical));
    }
    let e_pos = body.iter().position(|&b| matches!(b, b'e' | b'E'));
    let mantissa = e_pos.map_or(body, |p| &body[..p]);
    let dot_pos = mantissa.iter().position(|&b| b == b'.');
    if dot_pos.is_none() && e_pos.is_none() {
        return None;
    }
    let (int_p, frac_p) = dot_pos.map_or((mantissa, None), |p| {
        (&mantissa[..p], Some(&mantissa[p + 1..]))
    });
    if (int_p.is_empty() && frac_p.is_none_or(<[u8]>::is_empty))
        || !int_p.iter().all(u8::is_ascii_digit)
        || frac_p.is_some_and(|f| !f.iter().all(u8::is_ascii_digit))
    {
        return None;
    }
    let exp_p = if let Some(p) = e_pos {
        let ep = &body[p + 1..];
        let digits = ep
            .strip_prefix(b"+")
            .or_else(|| ep.strip_prefix(b"-"))
            .unwrap_or(ep);
        if digits.is_empty() || !digits.iter().all(u8::is_ascii_digit) {
            return None;
        }
        Some(&body[p..])
    } else {
        None
    };
    let canonical = !s.starts_with(b"+")
        && !int_p.is_empty()
        && (int_p.len() == 1 || int_p[0] != b'0')
        && frac_p.is_none_or(|f| !f.is_empty());
    Some(NumClass::Float(neg, int_p, frac_p, exp_p, canonical))
}

fn format_dec_int(neg: bool, body: &[u8]) -> Vec<u8> {
    let trimmed = trim_leading_zeros(body);
    let mut out = Vec::with_capacity(trimmed.len() + usize::from(neg));
    if neg && trimmed != b"0" {
        out.push(b'-');
    }
    out.extend_from_slice(trimmed);
    out
}

fn format_radix_vec(digits: &[u8], base: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(digits.len() + 8);
    let _ = radix_to_decimal(digits, base, &mut out);
    out
}

fn format_core_float(
    neg: bool,
    int_p: &[u8],
    frac_p: Option<&[u8]>,
    exp_p: Option<&[u8]>,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(int_p.len() + frac_p.map_or(0, <[u8]>::len) + 8);
    if neg {
        out.push(b'-');
    }
    out.extend_from_slice(if int_p.is_empty() {
        b"0"
    } else {
        trim_leading_zeros(int_p)
    });
    if let Some(frac) = frac_p {
        out.push(b'.');
        out.extend_from_slice(if frac.is_empty() { b"0" } else { frac });
    }
    if let Some(exp) = exp_p {
        out.extend_from_slice(exp);
    }
    out
}

pub(crate) fn resolve_yaml_scalar<'a>(
    decoded: Cow<'a, [u8]>,
    style: YamlScalarStyle,
    resolved_tag: Option<&str>,
) -> Result<YamlScalarValue<'a>, EditError> {
    if let Some(tag) = resolved_tag {
        return match tag {
            "!" | "!!str" | "tag:yaml.org,2002:str" => Ok(YamlScalarValue::String(decoded)),
            "!!null" | "tag:yaml.org,2002:null" => (decoded.is_empty()
                || matches!(decoded.as_ref(), b"~" | b"null" | b"Null" | b"NULL"))
            .then_some(YamlScalarValue::Null)
            .ok_or(EditError::SyntaxError),
            "!!bool" | "tag:yaml.org,2002:bool" => match decoded.as_ref() {
                b"true" | b"True" | b"TRUE" => Ok(YamlScalarValue::Bool(true)),
                b"false" | b"False" | b"FALSE" => Ok(YamlScalarValue::Bool(false)),
                _ => Err(EditError::SyntaxError),
            },
            "!!int" | "tag:yaml.org,2002:int" => match classify_core_num(&decoded) {
                Some(NumClass::DecInt(neg, body, _)) => Ok(YamlScalarValue::Int(
                    Cow::Owned(format_dec_int(neg, body)),
                    YamlNumStyle::Decimal,
                )),
                Some(NumClass::RadixInt(d, base, st)) => Ok(YamlScalarValue::Int(
                    Cow::Owned(format_radix_vec(d, base)),
                    st,
                )),
                _ => Err(EditError::SyntaxError),
            },
            "!!float" | "tag:yaml.org,2002:float" => match classify_core_num(&decoded) {
                Some(NumClass::NonFinite(f)) => Ok(YamlScalarValue::NonFinite(f)),
                Some(NumClass::Float(neg, int_p, frac_p, exp_p, _)) => Ok(YamlScalarValue::Float(
                    Cow::Owned(format_core_float(neg, int_p, frac_p, exp_p)),
                )),
                Some(NumClass::DecInt(neg, body, _)) => {
                    let mut d = format_dec_int(neg, body);
                    d.extend_from_slice(b".0");
                    Ok(YamlScalarValue::Float(Cow::Owned(d)))
                }
                Some(NumClass::RadixInt(digits, base, _)) => {
                    let mut d = format_radix_vec(digits, base);
                    d.extend_from_slice(b".0");
                    Ok(YamlScalarValue::Float(Cow::Owned(d)))
                }
                None => Err(EditError::SyntaxError),
            },
            _ => Ok(YamlScalarValue::String(decoded)),
        };
    }
    if style != YamlScalarStyle::Plain {
        return Ok(YamlScalarValue::String(decoded));
    }
    Ok(classify_core_plain(decoded))
}

#[inline]
fn classify_core_keyword(s: &[u8]) -> Option<TokenKind> {
    match *s.first()? {
        b'~' if s.len() == 1 => Some(TokenKind::NULL),
        b'n' | b'N' if matches!(s, b"null" | b"Null" | b"NULL") => Some(TokenKind::NULL),
        b't' | b'T' if matches!(s, b"true" | b"True" | b"TRUE") => Some(TokenKind::BOOL),
        b'f' | b'F' if matches!(s, b"false" | b"False" | b"FALSE") => Some(TokenKind::BOOL),
        _ => None,
    }
}

#[inline]
#[must_use]
pub(crate) fn classify_plain_token_kind_fast(raw: &[u8]) -> TokenKind {
    let Some(&first) = raw.first() else {
        return TokenKind::NULL;
    };
    if let Some(k) = classify_core_keyword(raw) {
        return k;
    }
    if matches!(first, b'0'..=b'9' | b'+' | b'-' | b'.')
        && !raw.iter().any(|&b| b == b'\n' || b == b'\r')
        && classify_core_num(raw).is_some()
    {
        return TokenKind::NUMBER;
    }
    TokenKind::SCALAR
}

#[inline]
fn classify_core_plain<'a>(decoded: Cow<'a, [u8]>) -> YamlScalarValue<'a> {
    let s = decoded.as_ref();
    let Some(&first) = s.first() else {
        return YamlScalarValue::Null;
    };
    match first {
        b'~' | b'n' | b'N' | b't' | b'T' | b'f' | b'F' => {
            return match classify_core_keyword(s) {
                Some(TokenKind::NULL) => YamlScalarValue::Null,
                Some(TokenKind::BOOL) => YamlScalarValue::Bool(matches!(first, b't' | b'T')),
                _ => YamlScalarValue::String(decoded),
            };
        }
        b'0'..=b'9' | b'+' | b'-' | b'.' => {}
        _ => return YamlScalarValue::String(decoded),
    }
    match classify_core_num(s) {
        Some(NumClass::NonFinite(f)) => YamlScalarValue::NonFinite(f),
        Some(NumClass::DecInt(_, _, true)) => YamlScalarValue::Int(decoded, YamlNumStyle::Decimal),
        Some(NumClass::DecInt(neg, body, false)) => {
            YamlScalarValue::Int(Cow::Owned(format_dec_int(neg, body)), YamlNumStyle::Decimal)
        }
        Some(NumClass::RadixInt(d, base, st)) => {
            YamlScalarValue::Int(Cow::Owned(format_radix_vec(d, base)), st)
        }
        Some(NumClass::Float(_, _, _, _, true)) => YamlScalarValue::Float(decoded),
        Some(NumClass::Float(neg, int_p, frac_p, exp_p, false)) => {
            YamlScalarValue::Float(Cow::Owned(format_core_float(neg, int_p, frac_p, exp_p)))
        }
        None => YamlScalarValue::String(decoded),
    }
}

#[inline]
fn trim_leading_zeros(b: &[u8]) -> &[u8] {
    b.iter().position(|&c| c != b'0').map_or(b"0", |p| &b[p..])
}

fn canonical_float_key(raw: &[u8]) -> Vec<u8> {
    let Some((neg, sig, exp)) = canonical_decimal(raw) else {
        return raw.to_vec();
    };
    if sig.is_empty() {
        return b"0.0".to_vec();
    }
    let mut out = Vec::with_capacity(sig.len() + 16);
    if neg {
        out.push(b'-');
    }
    out.extend_from_slice(&sig);
    out.push(b'e');
    out.extend_from_slice(alloc::format!("{exp}").as_bytes());
    out
}

/// Returns `true` if `s` must be quoted when emitted as a YAML scalar under `policy`.
#[must_use]
pub fn needs_quoting(s: &str, flow: bool, is_key: bool, policy: QuotingPolicy) -> bool {
    let b = s.as_bytes();
    if b.is_empty()
        || (is_key && (b.len() > 1024 || b == b"<<"))
        || b" \t,[]{}#&*!|>'\"%@`".contains(&b[0])
        || matches!(b[b.len() - 1], b' ' | b'\t' | b':')
        || (matches!(b[0], b'-' | b'?' | b':')
            && (b.len() == 1 || matches!(b[1], b' ' | b'\t') || (flow && is_flow_indicator(b[1]))))
        || ((b.starts_with(b"---") || b.starts_with(b"..."))
            && (b.len() == 3 || matches!(b[3], b' ' | b'\t')))
    {
        return true;
    }
    for (i, &c) in b.iter().enumerate() {
        if c < 0x20
            || c == 0x7F
            || (flow && is_flow_indicator(c))
            || (c == b':'
                && (i + 1 == b.len()
                    || matches!(b[i + 1], b' ' | b'\t')
                    || (flow && is_flow_indicator(b[i + 1]))))
            || (c == b'#' && i > 0 && matches!(b[i - 1], b' ' | b'\t'))
        {
            return true;
        }
    }
    if s.chars().any(|ch| !is_yaml_printable_char(ch))
        || !matches!(
            classify_core_plain(Cow::Borrowed(b)),
            YamlScalarValue::String(_)
        )
    {
        return true;
    }
    policy == QuotingPolicy::Yaml11Safe && is_yaml11_trap(s)
}

fn is_yaml11_trap(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() <= 5 {
        let mut low = [0u8; 5];
        for (dst, &src) in low.iter_mut().zip(b) {
            *dst = src.to_ascii_lowercase();
        }
        if matches!(
            &low[..b.len()],
            b"y" | b"n"
                | b"yes"
                | b"no"
                | b"on"
                | b"off"
                | b"true"
                | b"false"
                | b"null"
                | b"="
                | b"<<"
        ) {
            return true;
        }
    }
    looks_numeric_yaml11(b) || looks_iso_timestamp(b)
}

fn looks_numeric_yaml11(b: &[u8]) -> bool {
    let body = b
        .strip_prefix(b"+")
        .or_else(|| b.strip_prefix(b"-"))
        .unwrap_or(b);
    if body.is_empty() {
        return false;
    }
    if body.len() >= 3
        && body[0] == b'0'
        && matches!(body[1].to_ascii_lowercase(), b'b' | b'o' | b'x')
    {
        return true;
    }
    let scan_du = |mut p: usize| {
        while p < body.len() && (body[p].is_ascii_digit() || body[p] == b'_') {
            p += 1;
        }
        p
    };
    let mut i = scan_du(0);
    if (i > 0 && body[0] == b'_') || (i == 0 && body[0] != b'.') {
        return false;
    }
    if body.get(i) == Some(&b':') {
        while body.get(i) == Some(&b':') {
            let next = (i + 1..body.len().min(i + 3))
                .take_while(|&p| body[p].is_ascii_digit())
                .last()
                .map_or(i + 1, |p| p + 1);
            if next == i + 1 {
                return false;
            }
            i = next;
        }
        if body.get(i) == Some(&b'.') {
            i = scan_du(i + 1);
        }
        return i == body.len();
    }
    if i == body.len() {
        return true;
    }
    if body[i] == b'.' {
        i = scan_du(i + 1);
        if i == body.len() {
            return true;
        }
    }
    if !matches!(body[i], b'e' | b'E') {
        return false;
    }
    i += 1 + usize::from(matches!(body.get(i + 1), Some(b'+' | b'-')));
    i < body.len() && body[i..].iter().all(u8::is_ascii_digit)
}

fn looks_iso_timestamp(b: &[u8]) -> bool {
    if b.len() < 8 || b[4] != b'-' || !b[..4].iter().all(u8::is_ascii_digit) {
        return false;
    }
    let rest = &b[5..];
    let m = rest.iter().take_while(|c| c.is_ascii_digit()).count();
    if !(1..=2).contains(&m) || rest.get(m) != Some(&b'-') {
        return false;
    }
    let d_part = &rest[m + 1..];
    let d = d_part.iter().take_while(|c| c.is_ascii_digit()).count();
    (1..=2).contains(&d) && (d == d_part.len() || matches!(d_part[d], b'T' | b't' | b' '))
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ScalarFmtCtx<'a> {
    pub flow: bool,
    pub policy: QuotingPolicy,
    pub block_indent: usize,
    pub indent_step: usize,
    pub nl: &'a [u8],
}

/// Formats a UTF-8 string as a YAML scalar token `(TokenKind, token_flags, bytes)`.
#[must_use]
pub fn format_yaml_string(
    s: &str,
    preferred: Option<YamlScalarStyle>,
    flow: bool,
    is_key: bool,
    policy: QuotingPolicy,
    block_indent: usize,
    nl: &[u8],
) -> (TokenKind, u8, Vec<u8>) {
    format_yaml_string_ctx(
        s,
        preferred,
        is_key,
        ScalarFmtCtx {
            flow,
            policy,
            block_indent,
            indent_step: 2,
            nl,
        },
    )
}

#[must_use]
pub(crate) fn format_yaml_string_ctx(
    s: &str,
    preferred: Option<YamlScalarStyle>,
    is_key: bool,
    ctx: ScalarFmtCtx<'_>,
) -> (TokenKind, u8, Vec<u8>) {
    let has_ctrl_or_nl = s
        .chars()
        .any(|c| matches!(c, '\n' | '\r' | '\t') || !is_yaml_printable_char(c));
    if !ctx.flow
        && !is_key
        && matches!(
            preferred,
            Some(YamlScalarStyle::Literal | YamlScalarStyle::Folded)
        )
        && !s.contains('\r')
        && s.chars()
            .all(|c| matches!(c, '\n' | '\t') || is_yaml_printable_char(c))
        && let Some(blk) = format_literal_block_scalar(s, ctx.block_indent, ctx.indent_step, ctx.nl)
    {
        return (TokenKind::SCALAR, token_flags::BLOCK_SCALAR, blk);
    }
    if !has_ctrl_or_nl
        && (matches!(preferred, Some(YamlScalarStyle::Single))
            || (!matches!(preferred, Some(YamlScalarStyle::Double))
                && needs_quoting(s, ctx.flow, is_key, ctx.policy)
                && s.contains('"')
                && !s.contains('\'')))
    {
        return (
            TokenKind::STRING,
            token_flags::SINGLE_QUOTED,
            format_single_quoted(s),
        );
    }
    if !matches!(preferred, Some(YamlScalarStyle::Double))
        && !needs_quoting(s, ctx.flow, is_key, ctx.policy)
    {
        return (TokenKind::SCALAR, 0, s.as_bytes().to_vec());
    }
    (
        TokenKind::STRING,
        token_flags::DOUBLE_QUOTED,
        format_double_quoted(s),
    )
}

#[must_use]
pub(crate) fn format_single_quoted(s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() + 2);
    out.push(b'\'');
    for &b in s.as_bytes() {
        if b == b'\'' {
            out.extend_from_slice(b"''");
        } else {
            out.push(b);
        }
    }
    out.push(b'\'');
    out
}

#[must_use]
pub(crate) fn format_double_quoted(s: &str) -> Vec<u8> {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let (mut out, mut cbuf) = (Vec::with_capacity(s.len() + 2), [0u8; 4]);
    out.push(b'"');
    for ch in s.chars() {
        let esc: Option<&[u8]> = match ch {
            '"' => Some(b"\\\""),
            '\\' => Some(b"\\\\"),
            '\0' => Some(b"\\0"),
            '\x07' => Some(b"\\a"),
            '\x08' => Some(b"\\b"),
            '\t' => Some(b"\\t"),
            '\n' => Some(b"\\n"),
            '\x0B' => Some(b"\\v"),
            '\x0C' => Some(b"\\f"),
            '\r' => Some(b"\\r"),
            '\x1B' => Some(b"\\e"),
            '\u{0085}' => Some(b"\\N"),
            '\u{00A0}' => Some(b"\\_"),
            '\u{2028}' => Some(b"\\L"),
            '\u{2029}' => Some(b"\\P"),
            _ => None,
        };
        if let Some(e) = esc {
            out.extend_from_slice(e);
        } else if !is_yaml_printable_char(ch) {
            let cp = ch as u32;
            let (pfx, digits): (&[u8], _) = if cp <= 0xFF {
                (b"\\x", 2)
            } else if cp <= 0xFFFF {
                (b"\\u", 4)
            } else {
                (b"\\U", 8)
            };
            out.extend_from_slice(pfx);
            for sh in (0..digits).rev() {
                out.push(HEX[((cp >> (sh * 4)) & 0xF) as usize]);
            }
        } else {
            out.extend_from_slice(ch.encode_utf8(&mut cbuf).as_bytes());
        }
    }
    out.push(b'"');
    out
}

#[must_use]
pub(crate) fn format_literal_block_scalar(
    s: &str,
    content_indent: usize,
    indent_step: usize,
    nl: &[u8],
) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(s.len() + 16);
    out.push(b'|');
    if s.is_empty() {
        out.push(b'-');
        out.extend_from_slice(nl);
        return Some(out);
    }
    if s.bytes().all(|b| b == b'\n') {
        out.push(b'+');
        for _ in 0..=s.len() {
            out.extend_from_slice(nl);
        }
        return Some(out);
    }
    if s.split('\n')
        .find(|l| !l.is_empty())
        .is_some_and(|l| l.starts_with(' '))
    {
        if !(1..=9).contains(&indent_step) {
            return None;
        }
        out.push(b'0' + indent_step as u8);
    }
    let body = match s.strip_suffix('\n') {
        Some(stripped) => {
            if stripped.ends_with('\n') {
                out.push(b'+');
            }
            stripped
        }
        None => {
            out.push(b'-');
            s
        }
    };
    out.extend_from_slice(nl);
    for line in body.split('\n') {
        if !line.is_empty() {
            out.resize(out.len() + content_indent, b' ');
            out.extend_from_slice(line.as_bytes());
        }
        out.extend_from_slice(nl);
    }
    Some(out)
}

#[must_use]
pub(crate) fn format_yaml_f64(v: f64) -> Vec<u8> {
    if v.is_nan() {
        return b".nan".to_vec();
    }
    if v.is_infinite() {
        return (if v.is_sign_negative() {
            b"-.inf".as_slice()
        } else {
            b".inf"
        })
        .to_vec();
    }
    let mut s = alloc::format!("{v}");
    if !s.contains(['.', 'e', 'E']) {
        s.push_str(".0");
    }
    s.into_bytes()
}

#[must_use]
pub(crate) fn format_yaml_i64(value: i64, existing: Option<&[u8]>) -> Vec<u8> {
    format_int_with_radix(value, existing, false, true)
}

fn fold_break_at(raw: &[u8], i: &mut usize, out: &mut Vec<u8>, min_trim: usize) {
    while out.len() > min_trim && matches!(out.last(), Some(b' ' | b'\t')) {
        out.pop();
    }
    let mut breaks = 0usize;
    while *i < raw.len() {
        match raw[*i] {
            b'\r' | b'\n' => {
                *i += eol_len(raw, *i);
                breaks += 1;
            }
            b' ' | b'\t' => *i += 1,
            _ => break,
        }
    }
    if breaks == 1 {
        out.push(b' ');
    } else {
        out.resize(out.len() + breaks - 1, b'\n');
    }
}

fn parse_hex_exact(src: &[u8], start: usize, digits: usize) -> Result<u32, EditError> {
    let mut acc = 0u32;
    for &b in src
        .get(start..start + digits)
        .ok_or(EditError::SyntaxError)?
    {
        let nib = hex_nibble(b);
        if nib >= 16 {
            return Err(EditError::SyntaxError);
        }
        acc = (acc << 4) | u32::from(nib);
    }
    Ok(acc)
}

#[inline]
fn is_yaml_printable_char(ch: char) -> bool {
    let cp = ch as u32;
    (0x20..=0x7E).contains(&cp)
        || ((0xA1..=0xD7FF).contains(&cp) && !matches!(cp, 0x2028 | 0x2029))
        || ((0xE000..=0xFFFD).contains(&cp) && cp != 0xFEFF)
        || (0x1_0000..=0x10_FFFF).contains(&cp)
}
