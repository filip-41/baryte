//! JSON / JSONC / JSON5 lossless lexer, CST builder, scalar decoding/normalization, and
//! [`TreeTape`] projection.

#![forbid(unsafe_code)]

use alloc::{vec, vec::Vec};

use super::{JsonDialect, entry_value_node, member_key_token, root_value_node};
use crate::model::cst::editor::TapeProvenance;
use crate::model::cst::helpers::{
    MAX_RADIX_DIGITS, eol_len, radix_to_decimal, record_token_comments_to_facts,
};
use crate::model::cst::layout::{DelimitedFlow as DF, EditError as EE};
use crate::model::cst::source::{SourceBuf, SpanRef};
use crate::model::cst::tree::{
    ChildId, CstBuilder, CstTree, NodeId, TokenId, TriviaKind as TrK, TriviaPiece,
    node_flags as NF, token_flags as TF,
};
use crate::model::cst::{CstLimitError, SyntaxKind as SK, TokenKind as TK};
use crate::model::facts::{FactKind, FactStyle, TreeFacts};
use crate::model::{
    DEFAULT_MAX_DEPTH, DemandSink, NodeKind as NK, NodeRole as NR, SinkAction, TapeSink, TreeTape,
    decode_hex4_bytes, hex_nibble, node_flags as tape_flags, unescape_json_string,
};

/// Parses `src` into a lossless [`CstTree`] under `dialect` with [`DEFAULT_MAX_DEPTH`].
///
/// Guarantees `tree.render() == src.as_bytes()` byte-for-byte on success.
pub fn parse_json_cst(src: SourceBuf, dialect: JsonDialect) -> Result<CstTree, EE> {
    parse_json_cst_with_depth(src, dialect, DEFAULT_MAX_DEPTH)
}

/// Parses `src` into a lossless [`CstTree`] under `dialect` with an explicit nesting limit.
pub(crate) fn parse_json_cst_with_depth(
    src: SourceBuf,
    dialect: JsonDialect,
    max_depth: usize,
) -> Result<CstTree, EE> {
    parse_json_cst_streaming(src, dialect, max_depth)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LexKind {
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Colon,
    Comma,
    String,
    Ident,
    Number,
    KwNumber,
    Bool,
    Null,
    Eof,
}

impl LexKind {
    const fn token_kind(self) -> TK {
        match self {
            Self::String => TK::STRING,
            Self::Ident => TK::IDENT,
            Self::Number | Self::KwNumber => TK::NUMBER,
            Self::Bool => TK::BOOL,
            Self::Null => TK::NULL,
            Self::Eof => TK::EOF,
            _ => TK::PUNCT,
        }
    }
}

#[derive(Clone, Copy)]
struct StreamToken {
    kind: LexKind,
    flags: u8,
    span: SpanRef,
}

/// Zero-token-Vec streaming JSON/JSONC/JSON5 lexer using 1-token lookahead and 3 trivia buffers.
struct JsonStreamLexer {
    dialect: JsonDialect,
    pos: usize,
    cur: StreamToken,
    next: StreamToken,
    cur_lead: Vec<TriviaPiece>,
    cur_trail: Vec<TriviaPiece>,
    next_lead: Vec<TriviaPiece>,
    gap: Vec<TriviaPiece>,
}

impl JsonStreamLexer {
    fn new(b: &[u8], dialect: JsonDialect) -> Result<Self, EE> {
        let eof = StreamToken {
            kind: LexKind::Eof,
            flags: 0,
            span: SpanRef::source(0, 0)?,
        };
        let mut lex = Self {
            dialect,
            pos: 0,
            cur: eof,
            next: eof,
            cur_lead: Vec::with_capacity(8),
            cur_trail: Vec::with_capacity(8),
            next_lead: Vec::with_capacity(8),
            gap: Vec::with_capacity(8),
        };
        lex.pos = scan_trivia(b, 0, dialect, &mut lex.cur_lead)?;
        (lex.cur, lex.pos) = scan_next_token(b, lex.pos, dialect)?;
        if lex.cur.kind != LexKind::Eof {
            lex.fill_next(b)?;
        }
        Ok(lex)
    }

    #[inline]
    fn fill_next(&mut self, b: &[u8]) -> Result<(), EE> {
        self.pos = scan_trivia(b, self.pos, self.dialect, &mut self.gap)?;
        let (tok, end) = scan_next_token(b, self.pos, self.dialect)?;
        self.pos = end;
        let split = split_gap(self.cur.kind, tok.kind, &self.gap);
        self.cur_trail.extend_from_slice(&self.gap[..split]);
        self.next_lead.extend_from_slice(&self.gap[split..]);
        self.next = tok;
        Ok(())
    }

    #[inline]
    fn push_cur_as(&self, b: &mut CstBuilder, kind: TK) -> Result<TokenId, EE> {
        Ok(b.push_token(
            kind,
            self.cur.flags,
            self.cur.span,
            &self.cur_lead,
            &self.cur_trail,
        )?)
    }

    #[inline]
    fn emit(&mut self, b: &mut CstBuilder) -> Result<(), EE> {
        self.emit_as(b, self.cur.kind.token_kind())
    }

    #[inline]
    fn emit_as(&mut self, b: &mut CstBuilder, kind: TK) -> Result<(), EE> {
        self.push_cur_as(b, kind)?;
        self.advance(b.source_bytes())
    }

    #[inline]
    fn advance(&mut self, b: &[u8]) -> Result<(), EE> {
        core::mem::swap(&mut self.cur_lead, &mut self.next_lead);
        self.next_lead.clear();
        self.cur_trail.clear();
        self.cur = self.next;
        if self.cur.kind != LexKind::Eof {
            self.fill_next(b)?;
        }
        Ok(())
    }
}

#[inline]
fn decode_char_at(b: &[u8], i: usize) -> Option<char> {
    let first = *b.get(i)?;
    if first < 0x80 {
        return Some(first as char);
    }
    let w = if first < 0xE0 {
        2
    } else if first < 0xF0 {
        3
    } else {
        4
    };
    core::str::from_utf8(b.get(i..i + w)?).ok()?.chars().next()
}

macro_rules! lex_helpers {
    ($($(#[$m:meta])* $vis:vis fn $name:ident($($a:ident : $t:ty),*) -> $r:ty = $b:expr;)*) => {$(
        $(#[$m])* #[inline] $vis fn $name($($a: $t),*) -> $r { $b }
    )*};
}

lex_helpers!(
    fn decode_hex4(s: &[u8]) -> Option<u16> = (s.len() >= 4).then(|| decode_hex4_bytes(s[0], s[1], s[2], s[3])).flatten();
    fn is_json5_line_sep(b: &[u8], i: usize) -> bool = matches!(b[i..], [0xE2, 0x80, 0xA8 | 0xA9, ..]);
    fn skip_while(b: &[u8], start: usize, pred: fn(&u8) -> bool) -> usize = { let mut i = start; while i < b.len() && pred(&b[i]) { i += 1; } i };
    fn is_ident_start_char(ch: char) -> bool = ch.is_ascii_alphabetic() || matches!(ch, '_' | '$') || (!ch.is_ascii() && ch.is_alphabetic());
    fn is_ident_cont_char(ch: char) -> bool = is_ident_start_char(ch) || ch.is_ascii_digit() || matches!(ch, '\u{200C}' | '\u{200D}') || (!ch.is_ascii() && ch.is_alphanumeric());
    fn is_ident_cont_at(b: &[u8], i: usize) -> bool = b.get(i).is_some_and(|&c| if c.is_ascii() { c.is_ascii_alphanumeric() || matches!(c, b'_' | b'$') } else { decode_char_at(b, i).is_some_and(is_ident_cont_char) });
    /// Returns `true` if `s` is a valid JSON5 unquoted identifier key.
    #[must_use] pub(crate) fn is_valid_json5_ident(s: &str) -> bool = { let mut chars = s.chars(); chars.next().is_some_and(is_ident_start_char) && chars.all(is_ident_cont_char) };
    #[must_use] pub(crate) fn decode_json_string_or_ident(raw: &[u8], dialect: JsonDialect) -> Option<Vec<u8>> = decode_json_string_or_ident_checked(raw, dialect).ok();
);

pub(super) fn decode_u_escape(
    b: &[u8],
    pos: usize,
    pair_surrogate: bool,
) -> Result<(char, usize), EE> {
    let u1 = b
        .get(pos..pos + 4)
        .and_then(decode_hex4)
        .ok_or(EE::SyntaxError)?;
    if (0xD800..=0xDBFF).contains(&u1) {
        if pair_surrogate
            && b.get(pos + 4..pos + 6) == Some(b"\\u")
            && let Some(u2) = b.get(pos + 6..pos + 10).and_then(decode_hex4)
            && (0xDC00..=0xDFFF).contains(&u2)
        {
            let cp = 0x10000 + (((u32::from(u1) - 0xD800) << 10) | (u32::from(u2) - 0xDC00));
            return Ok((char::from_u32(cp).ok_or(EE::SyntaxError)?, 10));
        }
        return Err(EE::UnspellableValue);
    }
    if (0xDC00..=0xDFFF).contains(&u1) {
        return Err(EE::UnspellableValue);
    }
    Ok((char::from_u32(u32::from(u1)).ok_or(EE::SyntaxError)?, 4))
}

fn json5_extra_ws_len(b: &[u8], i: usize) -> usize {
    match b[i..] {
        [0x0B | 0x0C, ..] => 1,
        [0xC2, 0xA0, ..] => 2,
        [0xEF, 0xBB, 0xBF, ..]
        | [0xE1, 0x9A, 0x80, ..]
        | [0xE2, 0x80, 0x80..=0x8A | 0xAF, ..]
        | [0xE2, 0x81, 0x9F, ..]
        | [0xE3, 0x80, 0x80, ..] => 3,
        _ => 0,
    }
}

fn scan_trivia(
    b: &[u8],
    mut i: usize,
    dialect: JsonDialect,
    out: &mut Vec<TriviaPiece>,
) -> Result<usize, EE> {
    out.clear();
    while i < b.len() {
        match b[i] {
            b' ' | b'\t' => {
                let (ch, start) = (b[i], i);
                while i < b.len() && b[i] == ch {
                    i += 1;
                }
                let k = if ch == b'\t' { TrK::Tab } else { TrK::Space };
                TriviaPiece::push_split(out, k, false, start, i - start)?;
            }
            b'\r' | b'\n' => {
                let len = eol_len(b, i);
                out.push(TriviaPiece::new(TrK::Newline, false, i, len)?);
                i += len;
            }
            b'/' if dialect.allows_comments() && b.get(i + 1) == Some(&b'/') => {
                let start = i;
                i += 2;
                while i < b.len()
                    && !matches!(b[i], b'\n' | b'\r')
                    && !(dialect == JsonDialect::Json5 && is_json5_line_sep(b, i))
                {
                    i += 1;
                }
                TriviaPiece::push_split(out, TrK::LineComment, false, start, i - start)?;
            }
            b'/' if dialect.allows_comments() && b.get(i + 1) == Some(&b'*') => {
                let start = i;
                let end = b[i + 2..]
                    .windows(2)
                    .position(|w| w == b"*/")
                    .ok_or(EE::SyntaxError)?;
                i += 4 + end;
                TriviaPiece::push_split(out, TrK::BlockComment, false, start, i - start)?;
            }
            _ if dialect == JsonDialect::Json5 && is_json5_line_sep(b, i) => {
                out.push(TriviaPiece::new(TrK::Newline, false, i, 3)?);
                i += 3;
            }
            _ if dialect == JsonDialect::Json5 => {
                let w = json5_extra_ws_len(b, i);
                if w == 0 {
                    break;
                }
                out.push(TriviaPiece::new(TrK::Space, false, i, w)?);
                i += w;
            }
            _ => break,
        }
    }
    Ok(i)
}

fn split_gap(pk: LexKind, next: LexKind, gap: &[TriviaPiece]) -> usize {
    if let Some(nl) = gap.iter().position(|p| p.kind() == TrK::Newline) {
        return nl + 1;
    }
    match (pk, next) {
        (_, LexKind::Comma | LexKind::Eof) => gap.len(),
        (LexKind::Colon | LexKind::Comma, _) => gap
            .iter()
            .take_while(|p| p.kind().is_horizontal_ws())
            .count(),
        (LexKind::LBrace | LexKind::LBracket, _) => 0,
        (_, LexKind::RBrace | LexKind::RBracket) => gap
            .iter()
            .rposition(|p| p.kind().is_comment())
            .map_or(0, |c| c + 1),
        _ => 0,
    }
}

fn scan_string(b: &[u8], start: usize, dialect: JsonDialect) -> Result<(usize, u8), EE> {
    let quote = b[start];
    if quote == b'\'' && dialect != JsonDialect::Json5 {
        return Err(EE::SyntaxError);
    }
    let flags = if quote == b'\'' {
        TF::SINGLE_QUOTED
    } else {
        TF::DOUBLE_QUOTED
    };
    let mut i = start + 1;
    while i < b.len() {
        if quote == b'"' {
            while i + 8 <= b.len() {
                let w = u64::from_le_bytes(b[i..i + 8].try_into().unwrap());
                let stop = crate::kern::json::string_stop_bytes_8(w);
                if stop == 0 {
                    i += 8;
                    continue;
                }
                i += (stop.trailing_zeros() >> 3) as usize;
                if b[i] >= 0x80 {
                    i += 1;
                    continue;
                }
                break;
            }
            if i >= b.len() {
                break;
            }
        }
        if b[i] == quote {
            return Ok((i + 1, flags));
        }
        if b[i] == b'\\' {
            i += 1;
            let esc = *b.get(i).ok_or(EE::SyntaxError)?;
            match esc {
                b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => i += 1,
                b'u' if dialect == JsonDialect::Json5 => {
                    b.get(i + 1..i + 5)
                        .and_then(decode_hex4)
                        .ok_or(EE::SyntaxError)?;
                    i += 5;
                }
                b'u' => {
                    i += 1 + decode_u_escape(b, i + 1, true)
                        .map_err(|_| EE::SyntaxError)?
                        .1;
                }
                _ if dialect == JsonDialect::Json5 => match esc {
                    b'\r' | b'\n' => i += eol_len(b, i),
                    b'\'' | b'v' => i += 1,
                    b'0' if !b.get(i + 1).is_some_and(u8::is_ascii_digit) => i += 1,
                    b'x' if b
                        .get(i + 1..i + 3)
                        .is_some_and(|s| (hex_nibble(s[0]) | hex_nibble(s[1])) < 16) =>
                    {
                        i += 3
                    }
                    b'0'..=b'9' | b'x' => return Err(EE::SyntaxError),
                    _ => i += decode_char_at(b, i).ok_or(EE::SyntaxError)?.len_utf8(),
                },
                _ => return Err(EE::SyntaxError),
            }
        } else if b[i] < 0x20 && (dialect != JsonDialect::Json5 || matches!(b[i], b'\n' | b'\r')) {
            return Err(EE::SyntaxError);
        } else {
            i += 1;
        }
    }
    Err(EE::SyntaxError)
}

fn scan_number(b: &[u8], start: usize, dialect: JsonDialect) -> Result<usize, EE> {
    let mut i = start
        + usize::from(b[start] == b'-' || (dialect == JsonDialect::Json5 && b[start] == b'+'));
    if i >= b.len() {
        return Err(EE::SyntaxError);
    }
    if dialect == JsonDialect::Json5 {
        for kw in [b"Infinity".as_slice(), b"NaN"] {
            if b[i..].starts_with(kw) && !is_ident_cont_at(b, i + kw.len()) {
                return Ok(i + kw.len());
            }
        }
        if b[i] == b'0' && matches!(b.get(i + 1), Some(b'x' | b'X')) {
            let hex_start = i + 2;
            let end = skip_while(b, hex_start, u8::is_ascii_hexdigit);
            if end == hex_start {
                return Err(EE::SyntaxError);
            }
            let nz = skip_while(b, hex_start, |&c| c == b'0');
            if end - nz > MAX_RADIX_DIGITS {
                return Err(EE::Limit(CstLimitError::TokenTooLarge));
            }
            return Ok(end);
        }
    }
    let has_int = match b[i] {
        b'0' => {
            i += 1;
            if b.get(i).is_some_and(u8::is_ascii_digit) {
                return Err(EE::SyntaxError);
            }
            true
        }
        b'1'..=b'9' => {
            i = skip_while(b, i, u8::is_ascii_digit);
            true
        }
        b'.' if dialect == JsonDialect::Json5 => false,
        _ => return Err(EE::SyntaxError),
    };
    let mut has_frac = false;
    if b.get(i) == Some(&b'.') {
        let fs = i + 1;
        i = skip_while(b, fs, u8::is_ascii_digit);
        has_frac = i > fs;
        if !has_frac && dialect != JsonDialect::Json5 {
            return Err(EE::SyntaxError);
        }
    }
    if !has_int && !has_frac {
        return Err(EE::SyntaxError);
    }
    if matches!(b.get(i), Some(b'e' | b'E')) {
        i += 1 + usize::from(matches!(b.get(i + 1), Some(b'+' | b'-')));
        let end = skip_while(b, i, u8::is_ascii_digit);
        if end == i {
            return Err(EE::SyntaxError);
        }
        i = end;
    }
    Ok(i)
}

fn scan_ident(b: &[u8], start: usize) -> Result<usize, EE> {
    let (mut i, mut first) = (start, true);
    let ok = |ch: char, f: bool| {
        if f {
            is_ident_start_char(ch)
        } else {
            is_ident_cont_char(ch)
        }
    };
    while i < b.len() {
        let step = if b[i] == b'\\' {
            if b.get(i + 1) != Some(&b'u') {
                return Err(EE::SyntaxError);
            }
            let (ch, _) = decode_u_escape(b, i + 2, false).map_err(|_| EE::SyntaxError)?;
            if !ok(ch, first) {
                return Err(EE::SyntaxError);
            }
            6
        } else {
            let ch = decode_char_at(b, i).ok_or(EE::SyntaxError)?;
            if !ok(ch, first) {
                break;
            }
            ch.len_utf8()
        };
        i += step;
        first = false;
    }
    (i > start).then_some(i).ok_or(EE::SyntaxError)
}

#[inline]
fn scan_next_token(b: &[u8], i: usize, dialect: JsonDialect) -> Result<(StreamToken, usize), EE> {
    if i >= b.len() {
        return Ok((
            StreamToken {
                kind: LexKind::Eof,
                flags: 0,
                span: SpanRef::source(b.len(), 0)?,
            },
            b.len(),
        ));
    }
    let s = i;
    let (kind, flags, end) = match b[i] {
        b'{' | b'}' | b'[' | b']' | b':' | b',' => (
            match b[i] {
                b'{' => LexKind::LBrace,
                b'}' => LexKind::RBrace,
                b'[' => LexKind::LBracket,
                b']' => LexKind::RBracket,
                b':' => LexKind::Colon,
                _ => LexKind::Comma,
            },
            0,
            i + 1,
        ),
        b'"' | b'\'' => {
            let (e, fl) = scan_string(b, i, dialect)?;
            (LexKind::String, fl, e)
        }
        b'-' | b'0'..=b'9' => (LexKind::Number, 0, scan_number(b, i, dialect)?),
        b'+' | b'.' if dialect == JsonDialect::Json5 => {
            (LexKind::Number, 0, scan_number(b, i, dialect)?)
        }
        b't' | b'f' | b'n' if dialect != JsonDialect::Json5 => {
            let (kw, lk): (&[u8], _) = match b[i] {
                b't' => (b"true", LexKind::Bool),
                b'f' => (b"false", LexKind::Bool),
                _ => (b"null", LexKind::Null),
            };
            if b[i..].starts_with(kw) && !is_ident_cont_at(b, i + kw.len()) {
                (lk, 0, i + kw.len())
            } else {
                return Err(EE::SyntaxError);
            }
        }
        _ => {
            let e = scan_ident(b, i)?;
            let k = match &b[s..e] {
                b"true" | b"false" => LexKind::Bool,
                b"null" => LexKind::Null,
                b"Infinity" | b"NaN" if dialect == JsonDialect::Json5 => LexKind::KwNumber,
                _ if dialect == JsonDialect::Json5 => LexKind::Ident,
                _ => return Err(EE::SyntaxError),
            };
            (k, 0, e)
        }
    };
    Ok((
        StreamToken {
            kind,
            flags,
            span: SpanRef::source(s, end - s)?,
        },
        end,
    ))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ParseState {
    Value,
    Entry(bool),
    After,
}

fn parse_json_cst_streaming(
    src: SourceBuf,
    dialect: JsonDialect,
    max_depth: usize,
) -> Result<CstTree, EE> {
    let mut lexer = JsonStreamLexer::new(src.as_bytes(), dialect)?;
    let mut b = CstBuilder::new(dialect.format_id(), src);
    b.start_node(SK::ROOT, NF::FLOW, 0)?;
    let (mut stack, mut state) = (Vec::<bool>::with_capacity(32), ParseState::Value);
    loop {
        match state {
            ParseState::Value => match lexer.cur.kind {
                LexKind::LBrace | LexKind::LBracket => {
                    if stack.len() >= max_depth {
                        return Err(EE::SyntaxError);
                    }
                    let is_obj = lexer.cur.kind == LexKind::LBrace;
                    b.start_node(if is_obj { SK::OBJECT } else { SK::ARRAY }, NF::FLOW, 0)?;
                    lexer.emit(&mut b)?;
                    stack.push(is_obj);
                    state = ParseState::Entry(false);
                }
                LexKind::String
                | LexKind::Number
                | LexKind::KwNumber
                | LexKind::Bool
                | LexKind::Null => {
                    b.start_node(SK::SCALAR, NF::FLOW, 0)?;
                    lexer.emit(&mut b)?;
                    b.finish_node()?;
                    if stack.is_empty() {
                        break;
                    }
                    state = ParseState::After;
                }
                _ => return Err(EE::SyntaxError),
            },
            ParseState::Entry(after_comma) => {
                let is_obj = *stack.last().unwrap_or(&false);
                let close = if is_obj {
                    LexKind::RBrace
                } else {
                    LexKind::RBracket
                };
                if lexer.cur.kind == close {
                    if after_comma && !dialect.allows_trailing_comma() {
                        return Err(EE::SyntaxError);
                    }
                    lexer.emit(&mut b)?;
                    b.finish_node()?;
                    stack.pop();
                    if stack.is_empty() {
                        break;
                    }
                    state = ParseState::After;
                } else if !is_obj {
                    b.start_node(SK::ITEM, NF::FLOW, 0)?;
                    state = ParseState::Value;
                } else if lexer.cur.kind == LexKind::String
                    || (dialect == JsonDialect::Json5
                        && matches!(
                            lexer.cur.kind,
                            LexKind::Ident | LexKind::Bool | LexKind::Null | LexKind::KwNumber
                        ))
                {
                    b.start_node(SK::MEMBER, NF::FLOW, 0)?;
                    let kk = if lexer.cur.kind == LexKind::String {
                        TK::STRING
                    } else {
                        TK::IDENT
                    };
                    lexer.emit_as(&mut b, kk)?;
                    if lexer.cur.kind != LexKind::Colon {
                        return Err(EE::SyntaxError);
                    }
                    lexer.emit(&mut b)?;
                    state = ParseState::Value;
                } else {
                    return Err(EE::SyntaxError);
                }
            }
            ParseState::After => {
                let close = if *stack.last().unwrap_or(&false) {
                    LexKind::RBrace
                } else {
                    LexKind::RBracket
                };
                if lexer.cur.kind == LexKind::Comma {
                    lexer.emit(&mut b)?;
                    b.finish_node()?;
                    state = ParseState::Entry(true);
                } else if lexer.cur.kind == close {
                    b.finish_node()?;
                    lexer.emit(&mut b)?;
                    b.finish_node()?;
                    stack.pop();
                    if stack.is_empty() {
                        break;
                    }
                } else {
                    return Err(EE::SyntaxError);
                }
            }
        }
    }
    if lexer.cur.kind != LexKind::Eof {
        return Err(EE::SyntaxError);
    }
    lexer.push_cur_as(&mut b, TK::EOF)?;
    b.finish_node()?;
    Ok(b.finish()?)
}

pub(super) fn decode_json_string_or_ident_checked(
    raw: &[u8],
    dialect: JsonDialect,
) -> Result<Vec<u8>, EE> {
    if let Some(inner) = raw.strip_prefix(b"\"").and_then(|s| s.strip_suffix(b"\"")) {
        if dialect != JsonDialect::Json5 {
            if !inner.contains(&b'\\') {
                return Ok(inner.to_vec());
            }
            let mut out = Vec::with_capacity(inner.len());
            unescape_json_string(inner, &mut out).map_err(|_| EE::SyntaxError)?;
            return Ok(out);
        }
        return decode_json5_string_inner(inner);
    }
    if dialect != JsonDialect::Json5 {
        return Err(EE::SyntaxError);
    }
    if let Some(inner) = raw.strip_prefix(b"'").and_then(|s| s.strip_suffix(b"'")) {
        return decode_json5_string_inner(inner);
    }
    if !raw.contains(&b'\\') {
        return Ok(raw.to_vec());
    }
    let (mut out, mut i, mut buf) = (Vec::with_capacity(raw.len()), 0, [0u8; 4]);
    while i < raw.len() {
        if raw.get(i..i + 2) == Some(b"\\u") {
            let (ch, _) = decode_u_escape(raw, i + 2, false)?;
            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            i += 6;
        } else {
            out.push(raw[i]);
            i += 1;
        }
    }
    Ok(out)
}

fn decode_json5_string_inner(inner: &[u8]) -> Result<Vec<u8>, EE> {
    if !inner.contains(&b'\\') {
        return Ok(inner.to_vec());
    }
    let (mut out, mut i, mut cbuf) = (Vec::with_capacity(inner.len()), 0, [0u8; 4]);
    while i < inner.len() {
        if inner[i] != b'\\' {
            out.push(inner[i]);
            i += 1;
            continue;
        }
        i += 1;
        let esc = *inner.get(i).ok_or(EE::SyntaxError)?;
        match esc {
            b'\r' | b'\n' => i += eol_len(inner, i),
            _ if is_json5_line_sep(inner, i) => i += 3,
            b'"' | b'\'' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' | b'v' | b'0' => {
                out.push(match esc {
                    b'b' => 8,
                    b'f' => 12,
                    b'n' => b'\n',
                    b'r' => b'\r',
                    b't' => b'\t',
                    b'v' => 11,
                    b'0' => 0,
                    _ => esc,
                });
                i += 1;
            }
            b'x' => {
                let Some(&[h, l]) = inner.get(i + 1..i + 3) else {
                    return Err(EE::SyntaxError);
                };
                let (hi, lo) = (hex_nibble(h), hex_nibble(l));
                if (hi | lo) >= 16 {
                    return Err(EE::SyntaxError);
                }
                out.extend_from_slice(char::from((hi << 4) | lo).encode_utf8(&mut cbuf).as_bytes());
                i += 3;
            }
            b'u' => {
                let (ch, adv) = decode_u_escape(inner, i + 1, true)?;
                out.extend_from_slice(ch.encode_utf8(&mut cbuf).as_bytes());
                i += 1 + adv;
            }
            _ => {
                let ch = decode_char_at(inner, i).ok_or(EE::SyntaxError)?;
                out.extend_from_slice(ch.encode_utf8(&mut cbuf).as_bytes());
                i += ch.len_utf8();
            }
        }
    }
    Ok(out)
}

/// Normalizes a JSON5 number token into canonical strict-JSON bytes.
pub(crate) fn normalize_json_number(raw: &[u8], out: &mut Vec<u8>) -> Result<bool, EE> {
    let s = core::str::from_utf8(raw).map_err(|_| EE::SyntaxError)?;
    let (neg, body) = s
        .strip_prefix('-')
        .map_or_else(|| (false, s.strip_prefix('+').unwrap_or(s)), |r| (true, r));
    if matches!(body, "Infinity" | "NaN") {
        return Err(EE::UnspellableValue);
    }
    if let Some(hex) = body.strip_prefix("0x").or_else(|| body.strip_prefix("0X")) {
        if neg {
            out.push(b'-');
        }
        radix_to_decimal(hex.as_bytes(), 16, out)?;
        return Ok(true);
    }
    let e_pos = body.find(['e', 'E']);
    let mantissa = e_pos.map_or(body, |p| &body[..p]);
    if !s.starts_with('+') && !mantissa.starts_with('.') && !mantissa.ends_with('.') {
        out.extend_from_slice(raw);
        return Ok(false);
    }
    if neg {
        out.push(b'-');
    }
    if mantissa.starts_with('.') {
        out.push(b'0');
    }
    out.extend_from_slice(mantissa.as_bytes());
    if mantissa.ends_with('.') {
        out.push(b'0');
    }
    if let Some(p) = e_pos {
        out.extend_from_slice(&body.as_bytes()[p..]);
    }
    Ok(true)
}

fn json_escaped_inner_is_pure_ascii(inner: &[u8]) -> bool {
    let mut i = 0;
    while i < inner.len() {
        if inner[i] >= 0x80 {
            return false;
        }
        if inner[i] == b'\\' && inner.get(i + 1) == Some(&b'u') {
            match decode_u_escape(inner, i + 2, true) {
                Ok((ch, adv)) if ch.is_ascii() => i += 2 + adv,
                _ => return false,
            }
        } else {
            i += 1 + usize::from(inner[i] == b'\\');
        }
    }
    true
}

struct TapeProjector<'a> {
    tree: &'a CstTree,
    dialect: JsonDialect,
    sink: TapeSink<'a>,
    regs: <TapeSink<'a> as DemandSink>::Regs,
    facts: TreeFacts,
    prov: Vec<TapeProvenance>,
    scratch: Vec<u8>,
}

impl<'a> TapeProjector<'a> {
    #[inline]
    fn record_comments(&mut self, tid: TokenId, tape_idx: u32) {
        if self.tree.token(tid).is_some_and(|t| t.has_comment()) {
            record_token_comments_to_facts(self.tree, &mut self.facts, tid, tape_idx);
        }
    }

    #[inline]
    fn emit_src_or_bytes(
        &mut self,
        use_src: bool,
        off: u64,
        bytes: &[u8],
        nk: NK,
        role: NR,
        fl: u16,
    ) -> SinkAction {
        let (r, act) = if use_src {
            self.sink
                .on_scalar(self.regs, off, bytes.len() as u32, nk, role, fl)
        } else {
            self.sink.on_scalar_bytes(self.regs, bytes, nk, role, fl)
        };
        self.regs = r;
        act
    }

    #[inline]
    fn emit_scratch(&mut self, nk: NK, role: NR, fl: u16) -> SinkAction {
        let (r, act) = self
            .sink
            .on_scalar_bytes(self.regs, &self.scratch, nk, role, fl);
        self.regs = r;
        act
    }

    fn emit_str(&mut self, tid: TokenId, role: NR, tape_idx: u32) -> Result<SinkAction, EE> {
        let tok = self.tree.token(tid).ok_or(EE::InvalidTarget)?;
        let raw = self.tree.token_bytes(tid);
        if tok.has_flag(TF::SINGLE_QUOTED) {
            self.facts
                .push(tape_idx, FactKind::Style(FactStyle::Single));
        } else if tok.token_kind() == TK::IDENT {
            self.facts.push(tape_idx, FactKind::Style(FactStyle::Plain));
        }
        if !tok.span.is_synth()
            && tok.token_kind() == TK::STRING
            && !tok.has_flag(TF::SINGLE_QUOTED)
            && raw.len() >= 2
            && (self.dialect != JsonDialect::Json5 || !raw.contains(&b'\\'))
        {
            let inner = &raw[1..raw.len() - 1];
            let has_bs = inner.contains(&b'\\');
            let pure = if has_bs {
                json_escaped_inner_is_pure_ascii(inner)
            } else {
                inner.is_ascii()
            };
            let fl = (if has_bs { tape_flags::NEEDS_DECODE } else { 0 })
                | (if pure { tape_flags::PURE_ASCII } else { 0 });
            return Ok(self.emit_src_or_bytes(
                true,
                u64::from(tok.span.offset()) + 1,
                inner,
                NK::String,
                role,
                fl,
            ));
        }
        self.scratch.clear();
        self.scratch
            .extend_from_slice(&decode_json_string_or_ident_checked(raw, self.dialect)?);
        let fl = if self.scratch.is_ascii() {
            tape_flags::PURE_ASCII
        } else {
            0
        };
        Ok(self.emit_scratch(NK::String, role, fl))
    }

    fn emit_num(&mut self, tid: TokenId, role: NR, tape_idx: u32) -> Result<SinkAction, EE> {
        let tok = self.tree.token(tid).ok_or(EE::InvalidTarget)?;
        let raw = self.tree.token_bytes(tid);
        let body = raw
            .strip_prefix(b"-")
            .or_else(|| raw.strip_prefix(b"+"))
            .unwrap_or(raw);
        if body.starts_with(b"0x") || body.starts_with(b"0X") {
            self.facts.push(tape_idx, FactKind::Style(FactStyle::Hex));
        }
        if self.dialect == JsonDialect::Json5 && matches!(body, b"NaN" | b"Infinity") {
            let f = if body == b"NaN" {
                f64::NAN
            } else if raw.starts_with(b"-") {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
            let (r, act) = self
                .sink
                .on_typed_scalar(self.regs, f.to_bits(), 0, NK::Float, role, 0);
            self.regs = r;
            return Ok(act);
        }
        self.scratch.clear();
        let norm = normalize_json_number(raw, &mut self.scratch)?;
        let fl = if self
            .scratch
            .iter()
            .any(|&b| matches!(b, b'.' | b'e' | b'E'))
        {
            tape_flags::HAS_FRAC_OR_EXP
        } else if self
            .scratch
            .strip_prefix(b"-")
            .unwrap_or(&self.scratch)
            .len()
            <= 18
        {
            tape_flags::INT_FAST
        } else {
            0
        };
        Ok(if !tok.span.is_synth() && !norm {
            self.emit_src_or_bytes(
                true,
                u64::from(tok.span.offset()),
                raw,
                NK::Number,
                role,
                fl,
            )
        } else {
            self.emit_scratch(NK::Number, role, fl)
        })
    }
}

/// Projects a [`TreeTape`], optional [`TreeFacts`], and 1-to-1 [`TapeProvenance`] vector from a
/// JSON/JSONC/JSON5 [`CstTree`].
pub fn project_json_tape(
    tree: &CstTree,
) -> Result<(TreeTape<'_>, Option<TreeFacts>, Vec<TapeProvenance>), EE> {
    let dialect = JsonDialect::from_format_id(tree.format()).ok_or(EE::InvalidTarget)?;
    let root_val = root_value_node(tree).ok_or(EE::InvalidTarget)?;
    let mut sink = TapeSink::new(tree.source().as_bytes());
    let regs = sink.init_regs();
    let mut p = TapeProjector {
        tree,
        dialect,
        sink,
        regs,
        facts: TreeFacts::new(),
        prov: Vec::with_capacity(tree.nodes().len()),
        scratch: Vec::new(),
    };
    if let Some(eof) = tree
        .last_child_token(tree.root())
        .filter(|&t| tree.is_tok_kind(t, TK::EOF))
    {
        p.record_comments(eof, 0);
    }
    enum Work {
        Val(NodeId, NR, Option<TokenId>),
        Member(NodeId),
        Close(NodeId, NK),
    }
    let tok_off = |t: Option<TokenId>| {
        t.and_then(|t| tree.token(t))
            .map_or(0, |t| u64::from(t.span.offset()))
    };
    let mut stack = vec![Work::Val(root_val, NR::Value, None)];
    while let Some(item) = stack.pop() {
        let act = match item {
            Work::Close(nid, kind) => {
                let (r, a) = p.sink.on_close(p.regs, tok_off(tree.last_token(nid)), kind);
                p.regs = r;
                a
            }
            Work::Member(mn) => {
                let kt = member_key_token(tree, mn).ok_or(EE::InvalidTarget)?;
                let vn = entry_value_node(tree, mn).ok_or(EE::InvalidTarget)?;
                let ki = p.prov.len() as u32;
                p.record_comments(kt, ki);
                if let Some(col) = tree.child_tok(mn, 1) {
                    p.record_comments(col, ki);
                }
                let a = p.emit_str(kt, NR::Key, ki)?;
                p.prov.push(TapeProvenance::Direct(ChildId::token(kt)?));
                stack.push(Work::Val(vn, NR::Value, DF::item_comma_token(tree, mn)));
                a
            }
            Work::Val(nid, role, comma_tok) => {
                let kind = tree.kind_of(nid).ok_or(EE::InvalidTarget)?;
                let ti = p.prov.len() as u32;
                if let Some(ct) = comma_tok {
                    p.record_comments(ct, ti);
                }
                match kind {
                    SK::OBJECT | SK::ARRAY => {
                        let is_obj = kind == SK::OBJECT;
                        let nk = if is_obj { NK::Object } else { NK::Array };
                        let (ft, lt) = (tree.first_token(nid), tree.last_token(nid));
                        for t in [ft, lt].into_iter().flatten() {
                            p.record_comments(t, ti);
                        }
                        let (r, a) = p.sink.on_open(p.regs, tok_off(ft), nk, role);
                        p.regs = r;
                        p.prov.push(TapeProvenance::Direct(ChildId::node(nid)?));
                        stack.push(Work::Close(nid, nk));
                        for &c in tree.children_of(nid).iter().rev() {
                            let Some(cn) = c.as_node() else { continue };
                            if is_obj && tree.is_kind(cn, SK::MEMBER) {
                                stack.push(Work::Member(cn));
                            } else if !is_obj
                                && tree.is_kind(cn, SK::ITEM)
                                && let Some(vn) = entry_value_node(tree, cn)
                            {
                                stack.push(Work::Val(
                                    vn,
                                    NR::Value,
                                    DF::item_comma_token(tree, cn),
                                ));
                            }
                        }
                        a
                    }
                    SK::SCALAR => {
                        let tid = tree.first_token(nid).ok_or(EE::InvalidTarget)?;
                        let tok = tree.token(tid).ok_or(EE::InvalidTarget)?;
                        p.record_comments(tid, ti);
                        let a = match tok.token_kind() {
                            TK::STRING | TK::IDENT => p.emit_str(tid, role, ti)?,
                            TK::NUMBER => p.emit_num(tid, role, ti)?,
                            TK::NULL | TK::BOOL => {
                                let raw = tree.token_bytes(tid);
                                let nk = match raw {
                                    b"true" => NK::True,
                                    b"false" => NK::False,
                                    _ => NK::Null,
                                };
                                p.emit_src_or_bytes(
                                    !tok.span.is_synth(),
                                    u64::from(tok.span.offset()),
                                    raw,
                                    nk,
                                    role,
                                    0,
                                )
                            }
                            _ => return Err(EE::InvalidTarget),
                        };
                        p.prov.push(TapeProvenance::Direct(ChildId::node(nid)?));
                        a
                    }
                    _ => return Err(EE::InvalidTarget),
                }
            }
        };
        if act != SinkAction::Continue {
            p.sink.finish_regs(p.regs);
            return Err(EE::InvalidResult);
        }
    }
    p.sink.finish_regs(p.regs);
    let root_close = tree
        .last_token(root_val)
        .and_then(|t| tree.token(t))
        .map_or(0, |t| t.span.end() as u64);
    let tape = p.sink.finish(root_close).map_err(|_| EE::InvalidResult)?;
    let opt_facts = (!p.facts.is_empty()).then(|| {
        p.facts.finalize();
        p.facts
    });
    Ok((tape, opt_facts, p.prov))
}
