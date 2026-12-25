//! Strictly iterative lossless Lua 5.4 data-table CST parser, number/string codecs, and projector.

#![forbid(unsafe_code)]

use alloc::{borrow::Cow, vec, vec::Vec};

use super::{LuaOptions, root_value_node};
use crate::model::cst::editor::TapeProvenance;
use crate::model::cst::helpers::eol_len;
use crate::model::cst::layout::EditError as EE;
use crate::model::cst::source::{SourceBuf, SpanRef};
use crate::model::cst::tree::{
    ChildId, CstBuilder, CstTree, NodeId, TokenId, TriviaKind as TrK, TriviaPiece as Tp,
    node_flags as NF, token_flags as TF,
};
use crate::model::cst::{CstLimitError, FormatId, SyntaxKind as SK, TokenKind as TK};
use crate::model::facts::{FactKind, FactSpan, FactStyle, TreeFacts};
use crate::model::format::Duplicates;
use crate::model::write::{write_f64_json_bytes, write_i64_bytes, write_u64_bytes};
use crate::model::{
    DemandSink, NodeKind as NK, NodeRole as NR, SinkAction, TapeSink, TreeTape, node_flags,
};

pub(crate) const FLAG_LONG_STR: u8 = TF::BLOCK_SCALAR;
type TableEntry<'t> = (Cow<'t, [u8]>, Option<TokenId>, NodeId);

#[inline]
pub(crate) const fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}
#[inline]
pub(crate) const fn is_ident_cont(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}
#[inline]
pub(crate) const fn is_lua_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C)
}
#[inline]
fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

const LUA_KEYWORDS: &[&[u8]] = &[
    b"and",
    b"break",
    b"do",
    b"else",
    b"elseif",
    b"end",
    b"false",
    b"for",
    b"function",
    b"goto",
    b"if",
    b"in",
    b"local",
    b"nil",
    b"not",
    b"or",
    b"repeat",
    b"return",
    b"then",
    b"true",
    b"until",
    b"while",
];

pub(crate) fn is_lua_keyword(s: &[u8]) -> bool {
    LUA_KEYWORDS.binary_search(&s).is_ok()
}

pub(crate) fn is_valid_ident(s: &str) -> bool {
    let b = s.as_bytes();
    !b.is_empty()
        && is_ident_start(b[0])
        && b[1..].iter().all(|&c| is_ident_cont(c))
        && !is_lua_keyword(b)
}

pub(crate) fn match_long_open(b: &[u8], pos: usize) -> Option<(usize, usize)> {
    if b.get(pos) != Some(&b'[') {
        return None;
    }
    let eq = b[pos + 1..].iter().take_while(|&&c| c == b'=').count();
    (b.get(pos + 1 + eq) == Some(&b'[')).then_some((eq, eq + 2))
}

fn find_long_close(b: &[u8], mut p: usize, eq: usize) -> Option<usize> {
    while p.saturating_add(eq + 1) < b.len() {
        if b[p] == b']' && b[p + 1..p + 1 + eq].iter().all(|&c| c == b'=') && b[p + 1 + eq] == b']'
        {
            return Some(p);
        }
        p += 1;
    }
    None
}

/// Parsed Lua numeric literal value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LuaNumber {
    /// Signed 64-bit integer.
    Int(i64),
    /// Unsigned 64-bit integer (`> i64::MAX`).
    Uint(u64),
    /// IEEE-754 64-bit floating-point number (including `NaN`, `+inf`, `-inf`).
    Float(f64),
}

/// Parses a Lua numeric literal (decimal, scientific, hex integer, hex float, or non-finite
/// expression `0/0`, `1/0`, `-1/0`, `math.huge`, `-math.huge`).
pub fn parse_lua_number(raw: &[u8]) -> Result<LuaNumber, EE> {
    let s = core::str::from_utf8(raw)
        .map_err(|_| EE::SyntaxError)?
        .trim();
    if matches!(s, "math.huge" | "+math.huge") {
        return Ok(LuaNumber::Float(f64::INFINITY));
    }
    if s == "-math.huge" {
        return Ok(LuaNumber::Float(f64::NEG_INFINITY));
    }
    if let Some((l, r)) = s.split_once('/') {
        if !matches!(r.trim(), "0" | "0.0") {
            return Err(EE::SyntaxError);
        }
        return match l.trim() {
            "0" | "-0" | "+0" | "0.0" | "-0.0" => Ok(LuaNumber::Float(f64::NAN)),
            "1" | "+1" | "1.0" => Ok(LuaNumber::Float(f64::INFINITY)),
            "-1" | "-1.0" => Ok(LuaNumber::Float(f64::NEG_INFINITY)),
            _ => Err(EE::SyntaxError),
        };
    }
    let (neg, body) = s
        .strip_prefix('-')
        .map_or_else(|| (false, s.strip_prefix('+').unwrap_or(s)), |r| (true, r));
    let as_int = |v: u64| {
        if neg {
            (v <= (i64::MAX as u64) + 1).then_some(LuaNumber::Int(v.wrapping_neg() as i64))
        } else if v <= i64::MAX as u64 {
            Some(LuaNumber::Int(v as i64))
        } else {
            Some(LuaNumber::Uint(v))
        }
    };
    if let Some(hex) = body.strip_prefix("0x").or_else(|| body.strip_prefix("0X")) {
        if !hex.bytes().any(|c| matches!(c, b'.' | b'p' | b'P'))
            && let Ok(v) = u64::from_str_radix(hex, 16)
            && let Some(n) = as_int(v)
        {
            return Ok(n);
        }
        let f = parse_hex_float(hex.as_bytes())?;
        return Ok(LuaNumber::Float(if neg { -f } else { f }));
    }
    if !body.bytes().any(|c| matches!(c, b'.' | b'e' | b'E'))
        && let Ok(v) = body.parse::<u64>()
        && let Some(n) = as_int(v)
    {
        return Ok(n);
    }
    let f: f64 = s.parse().map_err(|_| EE::SyntaxError)?;
    f.is_finite()
        .then_some(LuaNumber::Float(f))
        .ok_or(EE::SyntaxError)
}

fn parse_hex_float(s: &[u8]) -> Result<f64, EE> {
    let (mut sig, mut bits, mut sticky) = (0u64, 0usize, false);
    let (mut frac_n, mut in_f, mut nz, mut lz_f, mut p, mut digs) =
        (0i32, false, false, 0i32, 0usize, 0usize);
    let mut has_exp = false;
    while p < s.len() {
        let b = s[p];
        p += 1;
        if b == b'.' && !in_f {
            in_f = true;
            continue;
        }
        if matches!(b, b'p' | b'P') {
            has_exp = true;
            break;
        }
        let d = u64::from(hex_val(b).ok_or(EE::SyntaxError)?);
        digs += 1;
        if !nz && d == 0 {
            lz_f += i32::from(in_f);
            continue;
        }
        nz = true;
        if in_f {
            frac_n += 1;
        }
        if bits < 60 {
            sig = (sig << 4) | d;
            bits += 4;
        } else {
            sticky |= d != 0;
            frac_n -= i32::from(!in_f);
        }
    }
    if digs == 0 {
        return Err(EE::SyntaxError);
    }
    let mut exp = 0i32;
    if has_exp {
        let eneg = s.get(p) == Some(&b'-');
        p += usize::from(matches!(s.get(p), Some(b'+' | b'-')));
        let es = p;
        while p < s.len() && s[p].is_ascii_digit() {
            exp = (exp * 10 + i32::from(s[p] - b'0')).min(100_000);
            p += 1;
        }
        if p == es || p != s.len() {
            return Err(EE::SyntaxError);
        }
        if eneg {
            exp = -exp;
        }
    }
    if !nz {
        return Ok(0.0);
    }
    let lz = sig.leading_zeros() as i32;
    sig <<= lz as u32;
    let mut msb = exp - 4 * (frac_n + lz_f) + (63 - lz);
    if msb > 1023 {
        return Ok(f64::INFINITY);
    }
    if msb < -1075 {
        return Ok(0.0);
    }
    let sh = if msb >= -1022 {
        11u32
    } else {
        (-1011 - msb) as u32
    };
    let (mut mant, half, stick) = if sh == 64 {
        (0u64, true, sticky || (sig & ((1u64 << 63) - 1)) != 0)
    } else {
        (
            sig >> sh,
            ((sig >> (sh - 1)) & 1) != 0,
            sticky || (sig & ((1u64 << (sh - 1)) - 1)) != 0,
        )
    };
    if half && (stick || (mant & 1) != 0) {
        mant += 1;
    }
    if msb < -1022 {
        return Ok(f64::from_bits(mant));
    }
    if mant == (1u64 << 53) {
        mant >>= 1;
        msb += 1;
        if msb > 1023 {
            return Ok(f64::INFINITY);
        }
    }
    Ok(f64::from_bits(
        (((msb + 1023) as u64) << 52) | (mant & ((1u64 << 52) - 1)),
    ))
}

fn decode_lua_escape(b: &[u8], i: usize, out: &mut Vec<u8>) -> Result<usize, EE> {
    let c = *b.get(i + 1).ok_or(EE::SyntaxError)?;
    match c {
        b'a' | b'b' | b'f' | b'n' | b'r' | b't' | b'v' | b'\\' | b'"' | b'\'' => {
            out.push(match c {
                b'a' => 0x07,
                b'b' => 0x08,
                b'f' => 0x0C,
                b'n' => b'\n',
                b'r' => b'\r',
                b't' => b'\t',
                b'v' => 0x0B,
                _ => c,
            });
            Ok(2)
        }
        b'\n' | b'\r' => {
            out.push(b'\n');
            Ok(2 + usize::from(
                b.get(i + 2)
                    .is_some_and(|&x| matches!(x, b'\n' | b'\r') && x != c),
            ))
        }
        b'z' => Ok(2 + b[i + 2..].iter().take_while(|&&x| is_lua_ws(x)).count()),
        b'x' => {
            let hi = hex_val(*b.get(i + 2).ok_or(EE::SyntaxError)?).ok_or(EE::SyntaxError)?;
            let lo = hex_val(*b.get(i + 3).ok_or(EE::SyntaxError)?).ok_or(EE::SyntaxError)?;
            out.push((hi << 4) | lo);
            Ok(4)
        }
        b'u' if b.get(i + 2) == Some(&b'{') => {
            let (mut p, mut cp) = (i + 3, 0u32);
            while p < b.len() && b[p] != b'}' {
                let nib = u32::from(hex_val(b[p]).ok_or(EE::SyntaxError)?);
                if cp > 0x10_FFFF {
                    return Err(EE::SyntaxError);
                }
                cp = (cp << 4) | nib;
                p += 1;
            }
            if p >= b.len() || p == i + 3 {
                return Err(EE::SyntaxError);
            }
            let mut cbuf = [0u8; 4];
            out.extend_from_slice(
                char::from_u32(cp)
                    .ok_or(EE::SyntaxError)?
                    .encode_utf8(&mut cbuf)
                    .as_bytes(),
            );
            Ok(p + 1 - i)
        }
        b'0'..=b'9' => {
            let (mut val, mut p) = (u32::from(c - b'0'), i + 2);
            while p < (i + 4).min(b.len()) && b[p].is_ascii_digit() {
                val = val * 10 + u32::from(b[p] - b'0');
                p += 1;
            }
            if val > 255 {
                return Err(EE::SyntaxError);
            }
            out.push(val as u8);
            Ok(p - i)
        }
        _ => Err(EE::SyntaxError),
    }
}

/// Decodes a raw Lua string literal (`"..."`, `'...'`, or `[=[...]=]`) into UTF-8 bytes.
pub fn decode_lua_string(raw: &[u8], flags: u8) -> Result<Cow<'_, [u8]>, EE> {
    if (flags & FLAG_LONG_STR) != 0 {
        let (eq, olen) = match_long_open(raw, 0).ok_or(EE::SyntaxError)?;
        if raw.len() < olen + eq + 2 {
            return Err(EE::SyntaxError);
        }
        let mut inner = &raw[olen..raw.len() - eq - 2];
        if inner.starts_with(b"\r\n") || inner.starts_with(b"\n\r") {
            inner = &inner[2..];
        } else if matches!(inner.first(), Some(b'\n' | b'\r')) {
            inner = &inner[1..];
        }
        if !inner.contains(&b'\r') {
            return Ok(Cow::Borrowed(inner));
        }
        let (mut out, mut i) = (Vec::with_capacity(inner.len()), 0);
        while i < inner.len() {
            if matches!(inner[i], b'\r' | b'\n')
                && inner
                    .get(i + 1)
                    .is_some_and(|&x| matches!(x, b'\r' | b'\n') && x != inner[i])
            {
                out.push(b'\n');
                i += 2;
            } else {
                out.push(if inner[i] == b'\r' { b'\n' } else { inner[i] });
                i += 1;
            }
        }
        return Ok(Cow::Owned(out));
    }
    let q = *raw.first().ok_or(EE::SyntaxError)?;
    let inner = (matches!(q, b'"' | b'\'') && raw.len() >= 2 && raw[raw.len() - 1] == q)
        .then(|| &raw[1..raw.len() - 1])
        .ok_or(EE::SyntaxError)?;
    if !inner.contains(&b'\\') {
        return Ok(Cow::Borrowed(inner));
    }
    let (mut out, mut i) = (Vec::with_capacity(inner.len()), 0);
    while i < inner.len() {
        if inner[i] == b'\\' {
            i += decode_lua_escape(inner, i, &mut out)?;
        } else {
            out.push(inner[i]);
            i += 1;
        }
    }
    core::str::from_utf8(&out).map_err(|_| EE::SyntaxError)?;
    Ok(Cow::Owned(out))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LKind {
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Eq,
    Comma,
    Semi,
    Ident,
    String,
    Number,
    Bool,
    Nil,
    Eof,
}

#[derive(Debug, Clone)]
struct LTok {
    kind: LKind,
    flags: u8,
    start: usize,
    end: usize,
    lead: Vec<Tp>,
    trail: Vec<Tp>,
}

fn scan_ws_comments(b: &[u8], mut i: usize, out: &mut Vec<Tp>) -> Result<usize, EE> {
    while i < b.len() {
        match b[i] {
            b' ' | b'\t' => {
                let (s, k) = (i, if b[i] == b'\t' { TrK::Tab } else { TrK::Space });
                while i < b.len() && b[i] == b[s] {
                    i += 1;
                }
                Tp::push_split(out, k, false, s, i - s)?;
            }
            0x0B | 0x0C => {
                out.push(Tp::new(TrK::Other, false, i, 1)?);
                i += 1;
            }
            b'\n' | b'\r' => {
                let l = eol_len(b, i);
                out.push(Tp::new(TrK::Newline, false, i, l)?);
                i += l;
            }
            b'-' if b.get(i + 1) == Some(&b'-') => {
                let s = i;
                i += 2;
                if let Some((eq, olen)) = match_long_open(b, i) {
                    i = find_long_close(b, i + olen, eq).ok_or(EE::SyntaxError)? + eq + 2;
                    Tp::push_split(out, TrK::BlockComment, false, s, i - s)?;
                } else {
                    i += b[i..]
                        .iter()
                        .take_while(|&&c| !matches!(c, b'\n' | b'\r'))
                        .count();
                    Tp::push_split(out, TrK::LineComment, false, s, i - s)?;
                }
            }
            _ => break,
        }
    }
    Ok(i)
}

fn scan_digits(b: &[u8], p: usize, hex: bool) -> usize {
    p + b[p..]
        .iter()
        .take_while(|&&c| {
            if hex {
                hex_val(c).is_some()
            } else {
                c.is_ascii_digit()
            }
        })
        .count()
}

fn scan_number_end(b: &[u8], start: usize) -> Result<usize, EE> {
    let mut p = start + usize::from(matches!(b.get(start), Some(b'+' | b'-')));
    if p >= b.len() {
        return Err(EE::SyntaxError);
    }
    if b[p..].starts_with(b"math.huge") && !b.get(p + 9).is_some_and(|&c| is_ident_cont(c)) {
        return Ok(p + 9);
    }
    let hex = b[p] == b'0' && matches!(b.get(p + 1), Some(b'x' | b'X'));
    if hex {
        p += 2;
    }
    let is = p;
    p = scan_digits(b, p, hex);
    let (id, mut fd) = (p - is, 0);
    if b.get(p) == Some(&b'.') {
        let fs = p + 1;
        p = scan_digits(b, fs, hex);
        fd = p - fs;
    }
    if id == 0 && fd == 0 {
        return Err(EE::SyntaxError);
    }
    if if hex {
        matches!(b.get(p), Some(b'p' | b'P'))
    } else {
        matches!(b.get(p), Some(b'e' | b'E'))
    } {
        let es = p + 1 + usize::from(matches!(b.get(p + 1), Some(b'+' | b'-')));
        p = scan_digits(b, es, false);
        if p == es {
            return Err(EE::SyntaxError);
        }
    }
    if b.get(p).is_some_and(|&c| is_ident_cont(c)) {
        return Err(EE::SyntaxError);
    }
    if !hex {
        let q = p + b[p..]
            .iter()
            .take_while(|&&c| matches!(c, b' ' | b'\t'))
            .count();
        if b.get(q) == Some(&b'/') {
            let r = q
                + 1
                + b[q + 1..]
                    .iter()
                    .take_while(|&&c| matches!(c, b' ' | b'\t'))
                    .count();
            if b.get(r) == Some(&b'0') {
                let end = r + 1 + usize::from(b.get(r + 1..r + 3) == Some(b".0")) * 2;
                if !b.get(end).is_some_and(|&c| is_ident_cont(c))
                    && parse_lua_number(&b[start..end]).is_ok()
                {
                    return Ok(end);
                }
            }
        }
    }
    Ok(p)
}

fn lex_lua(b: &[u8]) -> Result<Vec<LTok>, EE> {
    let (n, mut pos, mut pending, mut toks) = (b.len(), 0usize, Vec::new(), Vec::<LTok>::new());
    if b.starts_with(&[0xEF, 0xBB, 0xBF]) {
        pending.push(Tp::new(TrK::Other, false, 0, 3)?);
        pos = 3;
    }
    if b[pos..].starts_with(b"#!") {
        let s = pos;
        pos += b[pos..]
            .iter()
            .take_while(|&&c| !matches!(c, b'\n' | b'\r'))
            .count();
        Tp::push_split(&mut pending, TrK::Directive, false, s, pos - s)?;
        if pos < n {
            let l = eol_len(b, pos);
            pending.push(Tp::new(TrK::Newline, false, pos, l)?);
            pos += l;
        }
    }
    loop {
        pos = scan_ws_comments(b, pos, &mut pending)?;
        if let Some(prev) = toks.last_mut() {
            let split = if let Some(nl) = pending.iter().position(|p| p.kind() == TrK::Newline) {
                nl + 1
            } else if pos >= n {
                pending.len()
            } else if matches!(prev.kind, LKind::Eq | LKind::Comma | LKind::Semi) {
                pending
                    .iter()
                    .take_while(|p| p.kind().is_horizontal_ws())
                    .count()
            } else {
                0
            };
            prev.trail.extend_from_slice(&pending[..split]);
            pending.drain(..split);
        }
        if pos >= n {
            toks.push(LTok {
                kind: LKind::Eof,
                flags: 0,
                start: n,
                end: n,
                lead: pending,
                trail: Vec::new(),
            });
            return Ok(toks);
        }
        let (start, ch) = (pos, b[pos]);
        let (kind, flags, end) = match ch {
            b'{' => (LKind::LBrace, 0, pos + 1),
            b'}' => (LKind::RBrace, 0, pos + 1),
            b']' => (LKind::RBracket, 0, pos + 1),
            b',' => (LKind::Comma, 0, pos + 1),
            b';' => (LKind::Semi, 0, pos + 1),
            b'=' if b.get(pos + 1) != Some(&b'=') => (LKind::Eq, 0, pos + 1),
            b'[' => match match_long_open(b, pos) {
                Some((eq, olen)) => (
                    LKind::String,
                    FLAG_LONG_STR,
                    find_long_close(b, pos + olen, eq).ok_or(EE::SyntaxError)? + eq + 2,
                ),
                None => (LKind::LBracket, 0, pos + 1),
            },
            b'"' | b'\'' => {
                let (mut p, mut tmp) = (pos + 1, Vec::new());
                while p < n && b[p] != ch {
                    if matches!(b[p], b'\n' | b'\r') {
                        return Err(EE::SyntaxError);
                    }
                    p += if b[p] == b'\\' {
                        decode_lua_escape(b, p, &mut tmp)?
                    } else {
                        1
                    };
                }
                if p >= n {
                    return Err(EE::SyntaxError);
                }
                let fl = if ch == b'"' {
                    TF::DOUBLE_QUOTED
                } else {
                    TF::SINGLE_QUOTED
                };
                let _ = decode_lua_string(&b[pos..p + 1], fl)?;
                (LKind::String, fl, p + 1)
            }
            b'0'..=b'9' | b'+' | b'-' | b'.' => {
                let e = scan_number_end(b, pos)?;
                let _ = parse_lua_number(&b[pos..e])?;
                (LKind::Number, 0, e)
            }
            c if is_ident_start(c) => {
                if b[pos..].starts_with(b"math.huge")
                    && !b.get(pos + 9).is_some_and(|&x| is_ident_cont(x))
                {
                    (LKind::Number, 0, pos + 9)
                } else {
                    let p = pos
                        + 1
                        + b[pos + 1..]
                            .iter()
                            .take_while(|&&x| is_ident_cont(x))
                            .count();
                    let k = match &b[pos..p] {
                        b"true" | b"false" => LKind::Bool,
                        b"nil" => LKind::Nil,
                        _ => LKind::Ident,
                    };
                    (k, 0, p)
                }
            }
            _ => return Err(EE::SyntaxError),
        };
        toks.push(LTok {
            kind,
            flags,
            start,
            end,
            lead: core::mem::take(&mut pending),
            trail: Vec::new(),
        });
        pos = end;
    }
}

fn push_ltok(b: &mut CstBuilder, t: &LTok, tk: TK) -> Result<TokenId, EE> {
    Ok(b.push_token(
        tk,
        t.flags,
        SpanRef::source(t.start, t.end - t.start)?,
        &t.lead,
        &t.trail,
    )?)
}

fn lkind_to_tk(k: LKind) -> TK {
    match k {
        LKind::Ident => TK::IDENT,
        LKind::String => TK::STRING,
        LKind::Number => TK::NUMBER,
        LKind::Bool => TK::BOOL,
        LKind::Nil => TK::NULL,
        LKind::Eof => TK::EOF,
        _ => TK::PUNCT,
    }
}

/// Parses `src` into a lossless Lua [`CstTree`] with default options.
pub fn parse_lua_cst(src: SourceBuf) -> Result<CstTree, EE> {
    parse_lua_cst_with_options(src, LuaOptions::default())
}

/// Strictly iterative lossless Lua 5.4 data-table CST parser with depth & node budgets.
pub fn parse_lua_cst_with_options(src: SourceBuf, opts: LuaOptions) -> Result<CstTree, EE> {
    let raw = src.as_bytes().to_vec();
    let (b, toks) = (raw.as_slice(), lex_lua(raw.as_slice())?);
    let mut builder = CstBuilder::new(FormatId::Lua, src);
    builder.start_node(SK::ROOT, 0, 0)?;
    let (mut ti, mut used, mut depth) = (0usize, 0usize, 0usize);
    macro_rules! emit {
        ($tk:expr) => {{
            push_ltok(&mut builder, &toks[ti], $tk)?;
            ti += 1;
        }};
    }
    macro_rules! bump {
        () => {{
            if opts.max_nodes != 0 {
                used += 1;
                if used > opts.max_nodes {
                    return Err(EE::Limit(CstLimitError::NodeLimitExceeded));
                }
            }
        }};
    }
    macro_rules! word {
        () => {
            &b[toks[ti].start..toks[ti].end]
        };
    }

    if toks[ti].kind == LKind::Eof {
        builder.start_node(SK::OBJECT, 0, 0)?;
        builder.finish_node()?;
        push_ltok(&mut builder, &toks[ti], TK::EOF)?;
        builder.finish_node()?;
        return Ok(builder.finish()?);
    }
    let has_return = {
        let mut d = 0usize;
        toks.iter().any(|t| match t.kind {
            LKind::LBrace => {
                d += 1;
                false
            }
            LKind::RBrace => {
                d = d.saturating_sub(1);
                false
            }
            LKind::Ident if d == 0 && &b[t.start..t.end] == b"return" => true,
            _ => false,
        })
    };
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum FKind {
        Table,
        TopAssigns,
        Preamble,
    }
    #[derive(Clone, Copy)]
    struct Frame {
        kind: FKind,
        saw: bool,
        in_e: bool,
    }
    let (mut frames, mut want_val) = (Vec::<Frame>::new(), false);
    macro_rules! next_preamble {
        () => {{
            while toks[ti].kind == LKind::Semi {
                emit!(TK::PUNCT);
            }
            if toks[ti].kind == LKind::Ident && word!() == b"return" {
                emit!(TK::DIRECTIVE);
                want_val = true;
            } else {
                builder.start_node(SK::ENTRY, 0, 0)?;
                if toks[ti].kind == LKind::Ident && word!() == b"local" {
                    emit!(TK::DIRECTIVE);
                }
                if toks[ti].kind != LKind::Ident || is_lua_keyword(word!()) {
                    return Err(EE::SyntaxError);
                }
                emit!(TK::IDENT);
                if toks[ti].kind != LKind::Eq {
                    return Err(EE::SyntaxError);
                }
                emit!(TK::PUNCT);
                frames.push(Frame {
                    kind: FKind::Preamble,
                    saw: false,
                    in_e: true,
                });
                want_val = true;
            }
        }};
    }
    if has_return {
        next_preamble!();
    } else if toks[ti].kind == LKind::LBrace {
        want_val = true;
    } else if toks[ti].kind == LKind::Ident && !is_lua_keyword(word!()) {
        builder.start_node(SK::OBJECT, 0, 0)?;
        frames.push(Frame {
            kind: FKind::TopAssigns,
            saw: false,
            in_e: false,
        });
    } else {
        return Err(EE::SyntaxError);
    }

    loop {
        if want_val {
            want_val = false;
            bump!();
            match toks[ti].kind {
                LKind::LBrace => {
                    depth += 1;
                    if opts.max_depth != 0 && depth > opts.max_depth {
                        return Err(EE::Limit(CstLimitError::NodeLimitExceeded));
                    }
                    builder.start_node(SK::OBJECT, NF::FLOW, 0)?;
                    emit!(TK::PUNCT);
                    frames.push(Frame {
                        kind: FKind::Table,
                        saw: false,
                        in_e: false,
                    });
                }
                LKind::String | LKind::Number | LKind::Bool | LKind::Nil => {
                    builder.start_node(SK::SCALAR, 0, 0)?;
                    emit!(lkind_to_tk(toks[ti].kind));
                    builder.finish_node()?;
                }
                _ => return Err(EE::SyntaxError),
            }
            continue;
        }
        let Some(top) = frames.last_mut() else {
            while toks[ti].kind == LKind::Semi {
                emit!(TK::PUNCT);
            }
            if toks[ti].kind != LKind::Eof {
                return Err(EE::SyntaxError);
            }
            break;
        };
        match top.kind {
            FKind::Preamble => {
                if toks[ti].kind == LKind::Semi {
                    emit!(TK::PUNCT);
                }
                builder.finish_node()?;
                frames.pop();
                next_preamble!();
            }
            FKind::TopAssigns => {
                if top.in_e {
                    if toks[ti].kind == LKind::Semi {
                        emit!(TK::PUNCT);
                    }
                    builder.finish_node()?;
                    top.in_e = false;
                }
                while toks[ti].kind == LKind::Semi {
                    emit!(TK::PUNCT);
                }
                if toks[ti].kind == LKind::Eof {
                    builder.finish_node()?;
                    frames.pop();
                    break;
                }
                if toks[ti].kind != LKind::Ident || is_lua_keyword(word!()) {
                    return Err(EE::SyntaxError);
                }
                bump!();
                builder.start_node(SK::MEMBER, 0, 0)?;
                emit!(TK::IDENT);
                if toks[ti].kind != LKind::Eq {
                    return Err(EE::SyntaxError);
                }
                emit!(TK::PUNCT);
                (top.in_e, want_val) = (true, true);
            }
            FKind::Table => {
                if top.in_e {
                    if matches!(toks[ti].kind, LKind::Comma | LKind::Semi) {
                        emit!(TK::PUNCT);
                        builder.finish_node()?;
                        (top.in_e, top.saw) = (false, false);
                    } else if toks[ti].kind == LKind::RBrace {
                        builder.finish_node()?;
                        emit!(TK::PUNCT);
                        builder.finish_node()?;
                        frames.pop();
                        depth -= 1;
                        continue;
                    } else {
                        return Err(EE::SyntaxError);
                    }
                }
                if toks[ti].kind == LKind::RBrace {
                    emit!(TK::PUNCT);
                    builder.finish_node()?;
                    frames.pop();
                    depth -= 1;
                    continue;
                }
                if top.saw {
                    return Err(EE::SyntaxError);
                }
                bump!();
                if toks[ti].kind == LKind::LBracket {
                    builder.start_node(SK::MEMBER, NF::FLOW, 0)?;
                    emit!(TK::PUNCT);
                    if !matches!(toks[ti].kind, LKind::String | LKind::Number | LKind::Bool) {
                        return Err(EE::SyntaxError);
                    }
                    emit!(lkind_to_tk(toks[ti].kind));
                    if toks[ti].kind != LKind::RBracket {
                        return Err(EE::SyntaxError);
                    }
                    emit!(TK::PUNCT);
                    if toks[ti].kind != LKind::Eq {
                        return Err(EE::SyntaxError);
                    }
                    emit!(TK::PUNCT);
                } else if toks[ti].kind == LKind::Ident
                    && !is_lua_keyword(word!())
                    && toks.get(ti + 1).is_some_and(|t| t.kind == LKind::Eq)
                {
                    builder.start_node(SK::MEMBER, NF::FLOW, 0)?;
                    emit!(TK::IDENT);
                    emit!(TK::PUNCT);
                } else {
                    builder.start_node(SK::ITEM, NF::FLOW, 0)?;
                }
                (top.in_e, top.saw, want_val) = (true, true, true);
            }
        }
    }
    push_ltok(&mut builder, &toks[ti], TK::EOF)?;
    builder.finish_node()?;
    Ok(builder.finish()?)
}

pub(crate) fn is_array_table(tree: &CstTree, nid: NodeId) -> bool {
    let mut has_item = false;
    for &c in tree.children_of(nid) {
        match c.as_node().and_then(|cn| tree.kind_of(cn)) {
            Some(SK::MEMBER) => return false,
            Some(SK::ITEM) => has_item = true,
            _ => {}
        }
    }
    has_item
}

pub(crate) fn member_key_token(tree: &CstTree, mn: NodeId) -> Option<TokenId> {
    let kids = tree.children_of(mn);
    let t0 = kids.first()?.as_token()?;
    if tree.is_tok_kind(t0, TK::PUNCT) && tree.token_bytes(t0) == b"[" {
        kids.get(1)?.as_token()
    } else {
        Some(t0)
    }
}

pub(crate) fn entry_val_node(tree: &CstTree, en: NodeId) -> Option<NodeId> {
    tree.children_of(en).iter().find_map(|c| c.as_node())
}

pub(crate) fn decode_member_key_bytes<'a>(
    tree: &'a CstTree,
    mn: NodeId,
) -> Result<Cow<'a, [u8]>, EE> {
    let kt = member_key_token(tree, mn).ok_or(EE::InvalidTarget)?;
    let (tok, raw) = (
        tree.token(kt).ok_or(EE::InvalidTarget)?,
        tree.token_bytes(kt),
    );
    match tok.token_kind() {
        TK::IDENT | TK::BOOL => Ok(Cow::Borrowed(raw)),
        TK::STRING => decode_lua_string(raw, tok.flags),
        TK::NUMBER => {
            let mut buf = Vec::new();
            match parse_lua_number(raw)? {
                LuaNumber::Int(v) => write_i64_bytes(v, &mut buf),
                LuaNumber::Uint(v) => write_u64_bytes(v, &mut buf),
                LuaNumber::Float(f) if f.is_finite() => write_f64_json_bytes(f, &mut buf),
                LuaNumber::Float(_) => return Err(EE::SyntaxError),
            }
            Ok(Cow::Owned(buf))
        }
        _ => Err(EE::InvalidTarget),
    }
}

fn record_comments(tree: &CstTree, facts: &mut TreeFacts, tid: TokenId, ti: u32) {
    if !tree.token(tid).is_some_and(|t| t.has_comment()) {
        return;
    }
    for &p in tree
        .leading_trivia(tid)
        .iter()
        .chain(tree.trailing_trivia(tid))
    {
        if p.kind().is_comment()
            && let Some(sp) = if p.is_synth() {
                facts.push_arena(tree.trivia_bytes(p))
            } else {
                Some(FactSpan::source(u64::from(p.offset()), p.len()))
            }
        {
            facts.push(ti, FactKind::Comment(sp));
        }
    }
}

/// Projects a [`TreeTape`], optional [`TreeFacts`], and provenance map from a Lua [`CstTree`].
pub fn project_lua_tape(
    tree: &CstTree,
) -> Result<(TreeTape<'_>, Option<TreeFacts>, Vec<TapeProvenance>), EE> {
    project_lua_tape_with_options(tree, LuaOptions::default())
}

/// Strictly iterative `TreeTape`/`TreeFacts` projection from a Lua [`CstTree`] under `opts`.
pub fn project_lua_tape_with_options(
    tree: &CstTree,
    opts: LuaOptions,
) -> Result<(TreeTape<'_>, Option<TreeFacts>, Vec<TapeProvenance>), EE> {
    let root_val = root_value_node(tree).ok_or(EE::InvalidTarget)?;
    let mut sink = TapeSink::new(tree.source().as_bytes());
    let (mut regs, mut facts, mut prov) = (
        sink.init_regs(),
        TreeFacts::new(),
        Vec::with_capacity(tree.nodes().len()),
    );
    if let Some(eof) = tree
        .last_child_token(tree.root())
        .filter(|&t| tree.is_tok_kind(t, TK::EOF))
    {
        record_comments(tree, &mut facts, eof, 0);
    }
    enum Work<'t> {
        Val(NodeId, NR),
        Keyed(Cow<'t, [u8]>, Option<TokenId>, NodeId),
        Close(NodeId, NK),
    }
    let tok_off = |t: Option<TokenId>| {
        t.and_then(|t| tree.token(t))
            .map_or(0, |t| u64::from(t.span.offset()))
    };
    let mut stack: Vec<Work<'_>> = vec![Work::Val(root_val, NR::Value)];
    while let Some(item) = stack.pop() {
        let act = match item {
            Work::Close(nid, nk) => {
                let (r, a) = sink.on_close(regs, tok_off(tree.last_token(nid)), nk);
                regs = r;
                a
            }
            Work::Keyed(kb, ktok, vn) => {
                if let Some(kt) = ktok {
                    record_comments(tree, &mut facts, kt, prov.len() as u32);
                }
                let (r, a) = sink.on_scalar_bytes(
                    regs,
                    &kb,
                    NK::String,
                    NR::Key,
                    if kb.is_ascii() {
                        node_flags::PURE_ASCII
                    } else {
                        0
                    },
                );
                regs = r;
                prov.push(TapeProvenance::Direct(match ktok {
                    Some(kt) => ChildId::token(kt)?,
                    None => ChildId::node(vn)?,
                }));
                stack.push(Work::Val(vn, NR::Value));
                a
            }
            Work::Val(nid, role) => {
                let ti = prov.len() as u32;
                match tree.kind_of(nid) {
                    Some(SK::OBJECT) => {
                        let is_arr = is_array_table(tree, nid);
                        let nk = if is_arr { NK::Array } else { NK::Object };
                        for t in [tree.first_token(nid), tree.last_token(nid)]
                            .into_iter()
                            .flatten()
                        {
                            record_comments(tree, &mut facts, t, ti);
                        }
                        let (r, a) = sink.on_open(regs, tok_off(tree.first_token(nid)), nk, role);
                        regs = r;
                        prov.push(TapeProvenance::Direct(ChildId::node(nid)?));
                        stack.push(Work::Close(nid, nk));
                        if is_arr {
                            for &c in tree.children_of(nid).iter().rev() {
                                if let Some(cn) =
                                    c.as_node().filter(|&n| tree.kind_of(n) == Some(SK::ITEM))
                                    && let Some(vn) = entry_val_node(tree, cn)
                                {
                                    stack.push(Work::Val(vn, NR::Value));
                                }
                            }
                        } else {
                            let (mut pos_idx, mut entries): (u64, Vec<TableEntry<'_>>) =
                                (0, Vec::new());
                            for &c in tree.children_of(nid) {
                                let Some(cn) = c.as_node() else { continue };
                                if tree.kind_of(cn) == Some(SK::MEMBER) {
                                    entries.push((
                                        decode_member_key_bytes(tree, cn)?,
                                        member_key_token(tree, cn),
                                        entry_val_node(tree, cn).ok_or(EE::InvalidTarget)?,
                                    ));
                                } else if tree.kind_of(cn) == Some(SK::ITEM) {
                                    pos_idx += 1;
                                    let mut buf = Vec::new();
                                    write_u64_bytes(pos_idx, &mut buf);
                                    entries.push((
                                        Cow::Owned(buf),
                                        None,
                                        entry_val_node(tree, cn).ok_or(EE::InvalidTarget)?,
                                    ));
                                }
                            }
                            for (kb, kt, vn) in
                                filter_dups(entries, opts.duplicates)?.into_iter().rev()
                            {
                                stack.push(Work::Keyed(kb, kt, vn));
                            }
                        }
                        a
                    }
                    Some(SK::SCALAR) => {
                        let tid = tree.first_token(nid).ok_or(EE::InvalidTarget)?;
                        let (tok, raw) = (
                            tree.token(tid).ok_or(EE::InvalidTarget)?,
                            tree.token_bytes(tid),
                        );
                        record_comments(tree, &mut facts, tid, ti);
                        let (r, a) = match tok.token_kind() {
                            TK::STRING => {
                                let st = if tok.has_flag(FLAG_LONG_STR) {
                                    FactStyle::Literal
                                } else if tok.has_flag(TF::SINGLE_QUOTED) {
                                    FactStyle::Single
                                } else {
                                    FactStyle::Double
                                };
                                facts.push(ti, FactKind::Style(st));
                                let dec = decode_lua_string(raw, tok.flags)?;
                                sink.on_scalar_bytes(
                                    regs,
                                    &dec,
                                    NK::String,
                                    role,
                                    if dec.is_ascii() {
                                        node_flags::PURE_ASCII
                                    } else {
                                        0
                                    },
                                )
                            }
                            TK::NUMBER => {
                                let body = raw
                                    .strip_prefix(b"-")
                                    .or_else(|| raw.strip_prefix(b"+"))
                                    .unwrap_or(raw);
                                if body.starts_with(b"0x") || body.starts_with(b"0X") {
                                    facts.push(ti, FactKind::Style(FactStyle::Hex));
                                }
                                match parse_lua_number(raw)? {
                                    LuaNumber::Int(v) => {
                                        sink.on_typed_scalar(regs, v as u64, 0, NK::Int, role, 0)
                                    }
                                    LuaNumber::Uint(v) => {
                                        sink.on_typed_scalar(regs, v, 0, NK::Uint, role, 0)
                                    }
                                    LuaNumber::Float(f) => sink.on_typed_scalar(
                                        regs,
                                        f.to_bits(),
                                        0,
                                        NK::Float,
                                        role,
                                        0,
                                    ),
                                }
                            }
                            TK::BOOL => sink.on_scalar_bytes(
                                regs,
                                raw,
                                if raw == b"true" { NK::True } else { NK::False },
                                role,
                                0,
                            ),
                            TK::NULL => sink.on_scalar_bytes(regs, raw, NK::Null, role, 0),
                            _ => return Err(EE::InvalidTarget),
                        };
                        regs = r;
                        prov.push(TapeProvenance::Direct(ChildId::node(nid)?));
                        a
                    }
                    _ => return Err(EE::InvalidTarget),
                }
            }
        };
        if act != SinkAction::Continue {
            sink.finish_regs(regs);
            return Err(EE::InvalidResult);
        }
    }
    sink.finish_regs(regs);
    let rc = tree
        .last_token(root_val)
        .and_then(|t| tree.token(t))
        .map_or(0, |t| t.span.end() as u64);
    let tape = sink.finish(rc).map_err(|_| EE::InvalidResult)?;
    Ok((
        tape,
        (!facts.is_empty()).then(|| {
            facts.finalize();
            facts
        }),
        prov,
    ))
}

fn filter_dups<'t>(
    entries: Vec<TableEntry<'t>>,
    dups: Duplicates,
) -> Result<Vec<TableEntry<'t>>, EE> {
    if dups == Duplicates::All {
        return Ok(entries);
    }
    let mut out: Vec<TableEntry<'t>> = Vec::with_capacity(entries.len());
    for item in entries {
        if let Some(slot) = out
            .iter_mut()
            .find(|(ek, _, _)| ek.as_ref() == item.0.as_ref())
        {
            if dups == Duplicates::Refuse {
                return Err(EE::SyntaxError);
            }
            if dups == Duplicates::Last {
                *slot = item;
            }
        } else {
            out.push(item);
        }
    }
    Ok(out)
}
