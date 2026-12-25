//! JSON / JSONC / JSON5 lossless lexer, CST builder, scalar decoding/normalization, and
//! [`TreeTape`] projection.

#![forbid(unsafe_code)]

use alloc::vec;
use alloc::vec::Vec;

use super::{JsonDialect, entry_value_node, member_key_token, root_value_node};
use crate::model::cst::editor::TapeProvenance;
use crate::model::cst::layout::{DelimitedFlow, EditError};
use crate::model::cst::source::{SourceBuf, SpanRef};
use crate::model::cst::tree::{
    ChildId, CstBuilder, CstTree, NodeId, TokenId, TriviaKind, TriviaPiece, node_flags, token_flags,
};
use crate::model::cst::{SyntaxKind, TokenKind};
use crate::model::facts::{FactKind, FactSpan, FactStyle, TreeFacts};
use crate::model::{
    DEFAULT_MAX_DEPTH, DemandSink, NodeKind, NodeRole, SinkAction, TapeSink, TreeTape,
    decode_hex4_bytes, hex_nibble, node_flags as tape_flags, unescape_json_string,
};

/// Parses `src` into a lossless [`CstTree`] under `dialect` with [`DEFAULT_MAX_DEPTH`].
///
/// Guarantees `tree.render() == src.as_bytes()` byte-for-byte on success.
pub fn parse_json_cst(src: SourceBuf, dialect: JsonDialect) -> Result<CstTree, EditError> {
    parse_json_cst_with_depth(src, dialect, DEFAULT_MAX_DEPTH)
}

/// Parses `src` into a lossless [`CstTree`] under `dialect` with an explicit nesting limit.
pub fn parse_json_cst_with_depth(
    src: SourceBuf,
    dialect: JsonDialect,
    max_depth: usize,
) -> Result<CstTree, EditError> {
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
    const fn token_kind(self) -> TokenKind {
        match self {
            Self::LBrace
            | Self::RBrace
            | Self::LBracket
            | Self::RBracket
            | Self::Colon
            | Self::Comma => TokenKind::PUNCT,
            Self::String => TokenKind::STRING,
            Self::Ident => TokenKind::IDENT,
            Self::Number | Self::KwNumber => TokenKind::NUMBER,
            Self::Bool => TokenKind::BOOL,
            Self::Null => TokenKind::NULL,
            Self::Eof => TokenKind::EOF,
        }
    }
}

struct StreamToken {
    kind: LexKind,
    flags: u8,
    span: SpanRef,
}

/// Zero-token-Vec streaming JSON/JSONC/JSON5 lexer using a 1-token lookahead buffer and 3
/// reusable trivia scratch `Vec`s.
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
    fn new(b: &[u8], dialect: JsonDialect) -> Result<Self, EditError> {
        let mut lex = Self {
            dialect,
            pos: 0,
            cur: StreamToken {
                kind: LexKind::Eof,
                flags: 0,
                span: SpanRef::source(0, 0)?,
            },
            next: StreamToken {
                kind: LexKind::Eof,
                flags: 0,
                span: SpanRef::source(0, 0)?,
            },
            cur_lead: Vec::with_capacity(8),
            cur_trail: Vec::with_capacity(8),
            next_lead: Vec::with_capacity(8),
            gap: Vec::with_capacity(8),
        };
        lex.pos = scan_trivia(b, 0, dialect, &mut lex.cur_lead)?;
        let (t0, end0) = scan_next_token(b, lex.pos, dialect)?;
        lex.cur = t0;
        lex.pos = end0;
        if lex.cur.kind != LexKind::Eof {
            lex.fill_next(b)?;
        }
        Ok(lex)
    }

    #[inline]
    fn fill_next(&mut self, b: &[u8]) -> Result<(), EditError> {
        self.pos = scan_trivia(b, self.pos, self.dialect, &mut self.gap)?;
        let (tok, end) = scan_next_token(b, self.pos, self.dialect)?;
        self.pos = end;
        let split = split_gap(Some(self.cur.kind), tok.kind, &self.gap);
        if split > 0 {
            self.cur_trail.extend_from_slice(&self.gap[..split]);
        }
        if split < self.gap.len() {
            self.next_lead.extend_from_slice(&self.gap[split..]);
        }
        self.next = tok;
        Ok(())
    }

    #[inline]
    fn push_cur(&self, b: &mut CstBuilder) -> Result<TokenId, EditError> {
        Ok(b.push_token(
            self.cur.kind.token_kind(),
            self.cur.flags,
            self.cur.span,
            &self.cur_lead,
            &self.cur_trail,
        )?)
    }

    #[inline]
    fn push_cur_as(&self, b: &mut CstBuilder, kind: TokenKind) -> Result<TokenId, EditError> {
        Ok(b.push_token(
            kind,
            self.cur.flags,
            self.cur.span,
            &self.cur_lead,
            &self.cur_trail,
        )?)
    }

    #[inline]
    fn advance(&mut self, b: &[u8]) -> Result<(), EditError> {
        core::mem::swap(&mut self.cur_lead, &mut self.next_lead);
        self.next_lead.clear();
        self.cur_trail.clear();
        self.cur = StreamToken {
            kind: self.next.kind,
            flags: self.next.flags,
            span: self.next.span,
        };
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
    let width = if first < 0xE0 {
        2
    } else if first < 0xF0 {
        3
    } else {
        4
    };
    core::str::from_utf8(b.get(i..i + width)?)
        .ok()?
        .chars()
        .next()
}

#[inline]
fn decode_hex4(s: &[u8]) -> Option<u16> {
    (s.len() >= 4)
        .then(|| decode_hex4_bytes(s[0], s[1], s[2], s[3]))
        .flatten()
}

#[inline]
fn decode_hex_nibble(b: u8) -> Option<u8> {
    let v = hex_nibble(b);
    (v < 16).then_some(v)
}

/// Unified `\uXXXX` + optional surrogate-pair decoder starting at the 4 hex digits `b[pos..pos+4]`.
///
/// Returns `(decoded_char, consumed_bytes_after_u)`. Rejects malformed hex with `SyntaxError` and
/// unpaired surrogates with `UnspellableValue`.
fn decode_u_escape(b: &[u8], pos: usize, pair_surrogate: bool) -> Result<(char, usize), EditError> {
    let u1 = b
        .get(pos..pos + 4)
        .and_then(decode_hex4)
        .ok_or(EditError::SyntaxError)?;
    if (0xD800..=0xDBFF).contains(&u1) {
        if pair_surrogate
            && b.get(pos + 4..pos + 6) == Some(b"\\u")
            && let Some(u2) = b.get(pos + 6..pos + 10).and_then(decode_hex4)
            && (0xDC00..=0xDFFF).contains(&u2)
        {
            let cp = 0x10000 + (((u32::from(u1) - 0xD800) << 10) | (u32::from(u2) - 0xDC00));
            return Ok((char::from_u32(cp).ok_or(EditError::SyntaxError)?, 10));
        }
        return Err(EditError::UnspellableValue);
    }
    if (0xDC00..=0xDFFF).contains(&u1) {
        return Err(EditError::UnspellableValue);
    }
    Ok((
        char::from_u32(u32::from(u1)).ok_or(EditError::SyntaxError)?,
        4,
    ))
}

#[inline]
fn is_json5_line_sep(b: &[u8], i: usize) -> bool {
    i + 2 < b.len() && b[i] == 0xE2 && b[i + 1] == 0x80 && matches!(b[i + 2], 0xA8 | 0xA9)
}

fn json5_extra_ws_len(b: &[u8], i: usize) -> usize {
    match b[i] {
        0x0B | 0x0C => 1,
        0xC2 if b.get(i + 1) == Some(&0xA0) => 2,
        0xEF if b.get(i + 1..i + 3) == Some(&[0xBB, 0xBF]) => 3,
        0xE1 if b.get(i + 1..i + 3) == Some(&[0x9A, 0x80]) => 3,
        0xE2 if b.get(i + 1) == Some(&0x80)
            && b.get(i + 2)
                .is_some_and(|&c| matches!(c, 0x80..=0x8A | 0xAF)) =>
        {
            3
        }
        0xE2 if b.get(i + 1..i + 3) == Some(&[0x81, 0x9F]) => 3,
        0xE3 if b.get(i + 1..i + 3) == Some(&[0x80, 0x80]) => 3,
        _ => 0,
    }
}

fn scan_trivia(
    b: &[u8],
    mut i: usize,
    dialect: JsonDialect,
    out: &mut Vec<TriviaPiece>,
) -> Result<usize, EditError> {
    out.clear();
    while i < b.len() {
        match b[i] {
            b' ' | b'\t' => {
                let (ch, start) = (b[i], i);
                while i < b.len() && b[i] == ch {
                    i += 1;
                }
                let k = if ch == b'\t' {
                    TriviaKind::Tab
                } else {
                    TriviaKind::Space
                };
                TriviaPiece::push_split(out, k, false, start, i - start)?;
            }
            b'\r' | b'\n' => {
                let len = if b[i] == b'\r' && b.get(i + 1) == Some(&b'\n') {
                    2
                } else {
                    1
                };
                out.push(TriviaPiece::new(TriviaKind::Newline, false, i, len)?);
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
                TriviaPiece::push_split(out, TriviaKind::LineComment, false, start, i - start)?;
            }
            b'/' if dialect.allows_comments() && b.get(i + 1) == Some(&b'*') => {
                let start = i;
                let end = b[i + 2..]
                    .windows(2)
                    .position(|w| w == b"*/")
                    .ok_or(EditError::SyntaxError)?;
                i += 4 + end;
                TriviaPiece::push_split(out, TriviaKind::BlockComment, false, start, i - start)?;
            }
            _ if dialect == JsonDialect::Json5 && is_json5_line_sep(b, i) => {
                out.push(TriviaPiece::new(TriviaKind::Newline, false, i, 3)?);
                i += 3;
            }
            _ if dialect == JsonDialect::Json5 => {
                let w = json5_extra_ws_len(b, i);
                if w == 0 {
                    break;
                }
                out.push(TriviaPiece::new(TriviaKind::Space, false, i, w)?);
                i += w;
            }
            _ => break,
        }
    }
    Ok(i)
}

fn split_gap(prev: Option<LexKind>, next: LexKind, gap: &[TriviaPiece]) -> usize {
    let Some(pk) = prev else { return 0 };
    if let Some(nl) = gap.iter().position(|p| p.kind() == TriviaKind::Newline) {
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

fn scan_string(b: &[u8], start: usize, dialect: JsonDialect) -> Result<(usize, u8), EditError> {
    let quote = b[start];
    if quote == b'\'' && dialect != JsonDialect::Json5 {
        return Err(EditError::SyntaxError);
    }
    let flags = if quote == b'\'' {
        token_flags::SINGLE_QUOTED
    } else {
        token_flags::DOUBLE_QUOTED
    };
    let mut i = start + 1;
    while i < b.len() {
        if quote == b'"' {
            while i + 8 <= b.len() {
                let w = u64::from_le_bytes([
                    b[i],
                    b[i + 1],
                    b[i + 2],
                    b[i + 3],
                    b[i + 4],
                    b[i + 5],
                    b[i + 6],
                    b[i + 7],
                ]);
                let stop = crate::kern::json::string_stop_bytes_8(w);
                if stop == 0 {
                    i += 8;
                    continue;
                }
                i += (stop.trailing_zeros() >> 3) as usize;
                if b[i] >= 0x80 {
                    // `SourceBuf` already validated UTF-8; skip non-ASCII bytes safely.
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
            let esc = *b.get(i).ok_or(EditError::SyntaxError)?;
            match esc {
                b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => i += 1,
                b'u' => {
                    if dialect == JsonDialect::Json5 {
                        b.get(i + 1..i + 5)
                            .and_then(decode_hex4)
                            .ok_or(EditError::SyntaxError)?;
                        i += 5;
                    } else {
                        let (_, adv) =
                            decode_u_escape(b, i + 1, true).map_err(|_| EditError::SyntaxError)?;
                        i += 1 + adv;
                    }
                }
                _ if dialect == JsonDialect::Json5 => match esc {
                    b'\r' => i += if b.get(i + 1) == Some(&b'\n') { 2 } else { 1 },
                    b'\n' | b'\'' | b'v' => i += 1,
                    b'0' if !b.get(i + 1).is_some_and(u8::is_ascii_digit) => i += 1,
                    b'x' if b.get(i + 1..i + 3).is_some_and(|s| {
                        decode_hex_nibble(s[0]).is_some() && decode_hex_nibble(s[1]).is_some()
                    }) =>
                    {
                        i += 3
                    }
                    b'0'..=b'9' | b'x' => return Err(EditError::SyntaxError),
                    _ => {
                        i += decode_char_at(b, i)
                            .ok_or(EditError::SyntaxError)?
                            .len_utf8()
                    }
                },
                _ => return Err(EditError::SyntaxError),
            }
        } else if b[i] < 0x20 && (dialect != JsonDialect::Json5 || matches!(b[i], b'\n' | b'\r')) {
            return Err(EditError::SyntaxError);
        } else {
            i += 1;
        }
    }
    Err(EditError::SyntaxError)
}

fn scan_number(b: &[u8], start: usize, dialect: JsonDialect) -> Result<usize, EditError> {
    let mut i = start;
    if b[i] == b'-' || (dialect == JsonDialect::Json5 && b[i] == b'+') {
        i += 1;
    }
    if i >= b.len() {
        return Err(EditError::SyntaxError);
    }
    if dialect == JsonDialect::Json5 {
        for kw in [b"Infinity".as_slice(), b"NaN"] {
            if b[i..].starts_with(kw) && !is_ident_cont_at(b, i + kw.len()) {
                return Ok(i + kw.len());
            }
        }
        if b[i] == b'0' && matches!(b.get(i + 1), Some(b'x' | b'X')) {
            i += 2;
            let hs = i;
            while i < b.len() && b[i].is_ascii_hexdigit() {
                i += 1;
            }
            return (i > hs).then_some(i).ok_or(EditError::SyntaxError);
        }
    }
    let has_int = match b[i] {
        b'0' => {
            i += 1;
            if b.get(i).is_some_and(u8::is_ascii_digit) {
                return Err(EditError::SyntaxError);
            }
            true
        }
        b'1'..=b'9' => {
            while i < b.len() && b[i].is_ascii_digit() {
                i += 1;
            }
            true
        }
        b'.' if dialect == JsonDialect::Json5 => false,
        _ => return Err(EditError::SyntaxError),
    };
    let mut has_frac = false;
    if b.get(i) == Some(&b'.') {
        i += 1;
        let fs = i;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        has_frac = i > fs;
        if !has_frac && dialect != JsonDialect::Json5 {
            return Err(EditError::SyntaxError);
        }
    }
    if !has_int && !has_frac {
        return Err(EditError::SyntaxError);
    }
    if matches!(b.get(i), Some(b'e' | b'E')) {
        i += 1;
        if matches!(b.get(i), Some(b'+' | b'-')) {
            i += 1;
        }
        let es = i;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        if i == es {
            return Err(EditError::SyntaxError);
        }
    }
    Ok(i)
}

fn is_ident_start_char(ch: char) -> bool {
    ch.is_ascii_alphabetic() || matches!(ch, '_' | '$') || (!ch.is_ascii() && ch.is_alphabetic())
}

fn is_ident_cont_char(ch: char) -> bool {
    is_ident_start_char(ch)
        || ch.is_ascii_digit()
        || matches!(ch, '\u{200C}' | '\u{200D}')
        || (!ch.is_ascii() && ch.is_alphanumeric())
}

fn is_ident_cont_at(b: &[u8], i: usize) -> bool {
    b.get(i).is_some_and(|&c| {
        if c.is_ascii() {
            c.is_ascii_alphanumeric() || matches!(c, b'_' | b'$')
        } else {
            decode_char_at(b, i).is_some_and(is_ident_cont_char)
        }
    })
}

/// Returns `true` if `s` is a valid JSON5 unquoted identifier key.
#[must_use]
pub(crate) fn is_valid_json5_ident(s: &str) -> bool {
    let mut chars = s.chars();
    chars.next().is_some_and(is_ident_start_char) && chars.all(is_ident_cont_char)
}

fn scan_ident(b: &[u8], start: usize) -> Result<usize, EditError> {
    let (mut i, mut first) = (start, true);
    while i < b.len() {
        if b[i] == b'\\' {
            if b.get(i + 1) != Some(&b'u') {
                return Err(EditError::SyntaxError);
            }
            let (ch, _) = decode_u_escape(b, i + 2, false).map_err(|_| EditError::SyntaxError)?;
            let valid = if first {
                is_ident_start_char(ch)
            } else {
                is_ident_cont_char(ch)
            };
            if !valid {
                return Err(EditError::SyntaxError);
            }
            i += 6;
            first = false;
            continue;
        }
        let ch = decode_char_at(b, i).ok_or(EditError::SyntaxError)?;
        if !(if first {
            is_ident_start_char(ch)
        } else {
            is_ident_cont_char(ch)
        }) {
            break;
        }
        i += ch.len_utf8();
        first = false;
    }
    (i > start).then_some(i).ok_or(EditError::SyntaxError)
}

#[inline]
fn scan_next_token(
    b: &[u8],
    i: usize,
    dialect: JsonDialect,
) -> Result<(StreamToken, usize), EditError> {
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
        b'{' => (LexKind::LBrace, 0, i + 1),
        b'}' => (LexKind::RBrace, 0, i + 1),
        b'[' => (LexKind::LBracket, 0, i + 1),
        b']' => (LexKind::RBracket, 0, i + 1),
        b':' => (LexKind::Colon, 0, i + 1),
        b',' => (LexKind::Comma, 0, i + 1),
        b'"' | b'\'' => {
            let (e, fl) = scan_string(b, i, dialect)?;
            (LexKind::String, fl, e)
        }
        b'-' | b'0'..=b'9' => (LexKind::Number, 0, scan_number(b, i, dialect)?),
        b'+' | b'.' if dialect == JsonDialect::Json5 => {
            (LexKind::Number, 0, scan_number(b, i, dialect)?)
        }
        b't' if dialect != JsonDialect::Json5
            && b[i..].starts_with(b"true")
            && !is_ident_cont_at(b, i + 4) =>
        {
            (LexKind::Bool, 0, i + 4)
        }
        b'f' if dialect != JsonDialect::Json5
            && b[i..].starts_with(b"false")
            && !is_ident_cont_at(b, i + 5) =>
        {
            (LexKind::Bool, 0, i + 5)
        }
        b'n' if dialect != JsonDialect::Json5
            && b[i..].starts_with(b"null")
            && !is_ident_cont_at(b, i + 4) =>
        {
            (LexKind::Null, 0, i + 4)
        }
        _ => {
            let e = scan_ident(b, i)?;
            let k = match &b[s..e] {
                b"true" | b"false" => LexKind::Bool,
                b"null" => LexKind::Null,
                b"Infinity" | b"NaN" if dialect == JsonDialect::Json5 => LexKind::KwNumber,
                _ if dialect == JsonDialect::Json5 => LexKind::Ident,
                _ => return Err(EditError::SyntaxError),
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
    ObjStart,
    ObjKey,
    ArrStart,
    ArrItem,
    ObjAfter,
    ArrAfter,
    Done,
}

fn after_val(stack: &[bool]) -> ParseState {
    match stack.last() {
        Some(true) => ParseState::ObjAfter,
        Some(false) => ParseState::ArrAfter,
        None => ParseState::Done,
    }
}

fn parse_json_cst_streaming(
    src: SourceBuf,
    dialect: JsonDialect,
    max_depth: usize,
) -> Result<CstTree, EditError> {
    let mut lexer = JsonStreamLexer::new(src.as_bytes(), dialect)?;
    let mut b = CstBuilder::new(dialect.format_id(), src);
    b.start_node(SyntaxKind::ROOT, node_flags::FLOW, 0)?;
    let (mut stack, mut state) = (Vec::<bool>::with_capacity(32), ParseState::Value);
    loop {
        match state {
            ParseState::Value => match lexer.cur.kind {
                LexKind::LBrace | LexKind::LBracket => {
                    if stack.len() >= max_depth {
                        return Err(EditError::SyntaxError);
                    }
                    let is_obj = lexer.cur.kind == LexKind::LBrace;
                    b.start_node(
                        if is_obj {
                            SyntaxKind::OBJECT
                        } else {
                            SyntaxKind::ARRAY
                        },
                        node_flags::FLOW,
                        0,
                    )?;
                    lexer.push_cur(&mut b)?;
                    lexer.advance(b.source_bytes())?;
                    stack.push(is_obj);
                    state = if is_obj {
                        ParseState::ObjStart
                    } else {
                        ParseState::ArrStart
                    };
                }
                LexKind::String
                | LexKind::Number
                | LexKind::KwNumber
                | LexKind::Bool
                | LexKind::Null => {
                    b.start_node(SyntaxKind::SCALAR, node_flags::FLOW, 0)?;
                    lexer.push_cur(&mut b)?;
                    b.finish_node()?;
                    lexer.advance(b.source_bytes())?;
                    state = after_val(&stack);
                }
                _ => return Err(EditError::SyntaxError),
            },
            ParseState::ObjStart | ParseState::ObjKey => {
                if lexer.cur.kind == LexKind::RBrace {
                    if state == ParseState::ObjKey && !dialect.allows_trailing_comma() {
                        return Err(EditError::SyntaxError);
                    }
                    lexer.push_cur(&mut b)?;
                    b.finish_node()?;
                    lexer.advance(b.source_bytes())?;
                    stack.pop();
                    state = after_val(&stack);
                } else if lexer.cur.kind == LexKind::String
                    || (dialect == JsonDialect::Json5
                        && matches!(
                            lexer.cur.kind,
                            LexKind::Ident | LexKind::Bool | LexKind::Null | LexKind::KwNumber
                        ))
                {
                    b.start_node(SyntaxKind::MEMBER, node_flags::FLOW, 0)?;
                    let kk = if lexer.cur.kind == LexKind::String {
                        TokenKind::STRING
                    } else {
                        TokenKind::IDENT
                    };
                    lexer.push_cur_as(&mut b, kk)?;
                    lexer.advance(b.source_bytes())?;
                    if lexer.cur.kind != LexKind::Colon {
                        return Err(EditError::SyntaxError);
                    }
                    lexer.push_cur(&mut b)?;
                    lexer.advance(b.source_bytes())?;
                    state = ParseState::Value;
                } else {
                    return Err(EditError::SyntaxError);
                }
            }
            ParseState::ArrStart | ParseState::ArrItem => {
                if lexer.cur.kind == LexKind::RBracket {
                    if state == ParseState::ArrItem && !dialect.allows_trailing_comma() {
                        return Err(EditError::SyntaxError);
                    }
                    lexer.push_cur(&mut b)?;
                    b.finish_node()?;
                    lexer.advance(b.source_bytes())?;
                    stack.pop();
                    state = after_val(&stack);
                } else {
                    b.start_node(SyntaxKind::ITEM, node_flags::FLOW, 0)?;
                    state = ParseState::Value;
                }
            }
            ParseState::ObjAfter | ParseState::ArrAfter => {
                let is_obj = state == ParseState::ObjAfter;
                if lexer.cur.kind == LexKind::Comma {
                    lexer.push_cur(&mut b)?;
                    b.finish_node()?;
                    lexer.advance(b.source_bytes())?;
                    state = if is_obj {
                        ParseState::ObjKey
                    } else {
                        ParseState::ArrItem
                    };
                } else if lexer.cur.kind
                    == if is_obj {
                        LexKind::RBrace
                    } else {
                        LexKind::RBracket
                    }
                {
                    b.finish_node()?;
                    lexer.push_cur(&mut b)?;
                    b.finish_node()?;
                    lexer.advance(b.source_bytes())?;
                    stack.pop();
                    state = after_val(&stack);
                } else {
                    return Err(EditError::SyntaxError);
                }
            }
            ParseState::Done => {
                if lexer.cur.kind != LexKind::Eof {
                    return Err(EditError::SyntaxError);
                }
                lexer.push_cur(&mut b)?;
                b.finish_node()?;
                return Ok(b.finish()?);
            }
        }
    }
}

/// Decodes a JSON/JSON5 string or unquoted identifier key token into UTF-8 bytes.
#[must_use]
pub(crate) fn decode_json_string_or_ident(raw: &[u8], dialect: JsonDialect) -> Option<Vec<u8>> {
    decode_json_string_or_ident_checked(raw, dialect).ok()
}

pub(super) fn decode_json_string_or_ident_checked(
    raw: &[u8],
    dialect: JsonDialect,
) -> Result<Vec<u8>, EditError> {
    if let Some(inner) = raw.strip_prefix(b"\"").and_then(|s| s.strip_suffix(b"\"")) {
        if dialect != JsonDialect::Json5 {
            if !inner.contains(&b'\\') {
                return Ok(inner.to_vec());
            }
            let mut out = Vec::with_capacity(inner.len());
            unescape_json_string(inner, &mut out).map_err(|_| EditError::SyntaxError)?;
            return Ok(out);
        }
        return decode_json5_string_inner(inner);
    }
    if dialect != JsonDialect::Json5 {
        return Err(EditError::SyntaxError);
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

fn decode_json5_string_inner(inner: &[u8]) -> Result<Vec<u8>, EditError> {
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
        let esc = *inner.get(i).ok_or(EditError::SyntaxError)?;
        match esc {
            b'\r' => {
                i += if inner.get(i + 1) == Some(&b'\n') {
                    2
                } else {
                    1
                }
            }
            b'\n' => i += 1,
            _ if is_json5_line_sep(inner, i) => i += 3,
            b'"' | b'\'' | b'\\' | b'/' => {
                out.push(esc);
                i += 1;
            }
            b'b' | b'f' | b'n' | b'r' | b't' | b'v' | b'0' => {
                out.push(match esc {
                    b'b' => 8,
                    b'f' => 12,
                    b'n' => b'\n',
                    b'r' => b'\r',
                    b't' => b'\t',
                    b'v' => 11,
                    _ => 0,
                });
                i += 1;
            }
            b'x' => {
                let hi = inner
                    .get(i + 1)
                    .copied()
                    .and_then(decode_hex_nibble)
                    .ok_or(EditError::SyntaxError)?;
                let lo = inner
                    .get(i + 2)
                    .copied()
                    .and_then(decode_hex_nibble)
                    .ok_or(EditError::SyntaxError)?;
                out.extend_from_slice(char::from((hi << 4) | lo).encode_utf8(&mut cbuf).as_bytes());
                i += 3;
            }
            b'u' => {
                let (ch, adv) = decode_u_escape(inner, i + 1, true)?;
                out.extend_from_slice(ch.encode_utf8(&mut cbuf).as_bytes());
                i += 1 + adv;
            }
            _ => {
                let ch = decode_char_at(inner, i).ok_or(EditError::SyntaxError)?;
                out.extend_from_slice(ch.encode_utf8(&mut cbuf).as_bytes());
                i += ch.len_utf8();
            }
        }
    }
    Ok(out)
}

fn hex_to_decimal(hex: &[u8], out: &mut Vec<u8>) -> Result<(), EditError> {
    let mut digits: Vec<u8> = vec![0];
    for &b in hex {
        let nib = decode_hex_nibble(b).ok_or(EditError::SyntaxError)?;
        let mut carry = u32::from(nib);
        for d in &mut digits {
            let v = u32::from(*d) * 16 + carry;
            *d = (v % 10) as u8;
            carry = v / 10;
        }
        while carry > 0 {
            digits.push((carry % 10) as u8);
            carry /= 10;
        }
    }
    while digits.len() > 1 && digits.last() == Some(&0) {
        digits.pop();
    }
    out.extend(digits.iter().rev().map(|&d| b'0' + d));
    Ok(())
}

/// Normalizes a JSON5 number token into canonical strict-JSON bytes, returning `Err(UnspellableValue)`
/// for `NaN`/`Infinity`. Returns `Ok(true)` if the spelling was modified.
pub(crate) fn normalize_json_number(raw: &[u8], out: &mut Vec<u8>) -> Result<bool, EditError> {
    let s = core::str::from_utf8(raw).map_err(|_| EditError::SyntaxError)?;
    let (neg, body) = s
        .strip_prefix('-')
        .map_or_else(|| (false, s.strip_prefix('+').unwrap_or(s)), |r| (true, r));
    if matches!(body, "Infinity" | "NaN") {
        return Err(EditError::UnspellableValue);
    }
    if let Some(hex) = body.strip_prefix("0x").or_else(|| body.strip_prefix("0X")) {
        if neg {
            out.push(b'-');
        }
        hex_to_decimal(hex.as_bytes(), out)?;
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
        if inner[i] == b'\\' {
            i += 1;
            if inner.get(i) == Some(&b'u') {
                let Ok((ch, adv)) = decode_u_escape(inner, i + 1, true) else {
                    return false;
                };
                if !ch.is_ascii() {
                    return false;
                }
                i += 1 + adv;
            } else {
                i += 1;
            }
        } else {
            i += 1;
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
        if !self.tree.token(tid).is_some_and(|t| t.has_comment()) {
            return;
        }
        self.record_comments_cold(tid, tape_idx);
    }

    #[cold]
    fn record_comments_cold(&mut self, tid: TokenId, tape_idx: u32) {
        for &p in self
            .tree
            .leading_trivia(tid)
            .iter()
            .chain(self.tree.trailing_trivia(tid))
        {
            if p.kind().is_comment() {
                let span = if p.is_synth() {
                    let Some(s) = self.facts.push_arena(self.tree.trivia_bytes(p)) else {
                        continue;
                    };
                    s
                } else {
                    FactSpan::source(u64::from(p.offset()), p.len())
                };
                self.facts.push(tape_idx, FactKind::Comment(span));
            }
        }
    }

    fn emit_str(
        &mut self,
        tid: TokenId,
        role: NodeRole,
        tape_idx: u32,
    ) -> Result<SinkAction, EditError> {
        let tok = self.tree.token(tid).ok_or(EditError::InvalidTarget)?;
        let raw = self.tree.token_bytes(tid);
        if tok.has_flag(token_flags::SINGLE_QUOTED) {
            self.facts
                .push(tape_idx, FactKind::Style(FactStyle::Single));
        } else if tok.token_kind() == TokenKind::IDENT {
            self.facts.push(tape_idx, FactKind::Style(FactStyle::Plain));
        }
        let (r, act) = if !tok.span.is_synth()
            && tok.token_kind() == TokenKind::STRING
            && !tok.has_flag(token_flags::SINGLE_QUOTED)
            && raw.len() >= 2
            && (self.dialect != JsonDialect::Json5 || !raw.contains(&b'\\'))
        {
            let inner = &raw[1..raw.len() - 1];
            let has_bs = inner.contains(&b'\\');
            let pure_ascii = if has_bs {
                json_escaped_inner_is_pure_ascii(inner)
            } else {
                inner.is_ascii()
            };
            let fl = (if has_bs { tape_flags::NEEDS_DECODE } else { 0 })
                | (if pure_ascii {
                    tape_flags::PURE_ASCII
                } else {
                    0
                });
            self.sink.on_scalar(
                self.regs,
                u64::from(tok.span.offset()) + 1,
                inner.len() as u32,
                NodeKind::String,
                role,
                fl,
            )
        } else {
            self.scratch.clear();
            self.scratch
                .extend_from_slice(&decode_json_string_or_ident_checked(raw, self.dialect)?);
            let fl = if self.scratch.is_ascii() {
                tape_flags::PURE_ASCII
            } else {
                0
            };
            self.sink
                .on_scalar_bytes(self.regs, &self.scratch, NodeKind::String, role, fl)
        };
        self.regs = r;
        Ok(act)
    }

    fn emit_num(
        &mut self,
        tid: TokenId,
        role: NodeRole,
        tape_idx: u32,
    ) -> Result<SinkAction, EditError> {
        let tok = self.tree.token(tid).ok_or(EditError::InvalidTarget)?;
        let raw = self.tree.token_bytes(tid);
        let body = raw
            .strip_prefix(b"-")
            .or_else(|| raw.strip_prefix(b"+"))
            .unwrap_or(raw);
        if body.starts_with(b"0x") || body.starts_with(b"0X") {
            self.facts.push(tape_idx, FactKind::Style(FactStyle::Hex));
        }
        let (r, act) = if self.dialect == JsonDialect::Json5 && matches!(body, b"NaN" | b"Infinity")
        {
            let f = if body == b"NaN" {
                f64::NAN
            } else if raw.starts_with(b"-") {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
            self.sink
                .on_typed_scalar(self.regs, f.to_bits(), 0, NodeKind::Float, role, 0)
        } else {
            self.scratch.clear();
            let norm = normalize_json_number(raw, &mut self.scratch)?;
            let has_frac_or_exp = self
                .scratch
                .iter()
                .any(|&b| matches!(b, b'.' | b'e' | b'E'));
            let fl = if has_frac_or_exp {
                tape_flags::HAS_FRAC_OR_EXP
            } else {
                let digits = self
                    .scratch
                    .strip_prefix(b"-")
                    .unwrap_or(&self.scratch)
                    .len();
                if digits <= 18 {
                    tape_flags::INT_FAST
                } else {
                    0
                }
            };
            if !tok.span.is_synth() && !norm {
                self.sink.on_scalar(
                    self.regs,
                    u64::from(tok.span.offset()),
                    raw.len() as u32,
                    NodeKind::Number,
                    role,
                    fl,
                )
            } else {
                self.sink
                    .on_scalar_bytes(self.regs, &self.scratch, NodeKind::Number, role, fl)
            }
        };
        self.regs = r;
        Ok(act)
    }
}

/// Projects a [`TreeTape`], optional [`TreeFacts`], and 1-to-1 [`TapeProvenance`] vector from a
/// JSON/JSONC/JSON5 [`CstTree`].
pub fn project_json_tape(
    tree: &CstTree,
) -> Result<(TreeTape<'_>, Option<TreeFacts>, Vec<TapeProvenance>), EditError> {
    let dialect = JsonDialect::from_format_id(tree.format()).ok_or(EditError::InvalidTarget)?;
    let root_val = root_value_node(tree).ok_or(EditError::InvalidTarget)?;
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
    // Record EOF trailing comments against root node 0 BEFORE the main preorder walk so
    // `TreeFacts.entries` stays ascending and `TreeFacts::finalize` avoids sorting.
    if let Some(eof_tid) = tree
        .children_of(tree.root())
        .last()
        .and_then(|c| c.as_token())
        && tree
            .token(eof_tid)
            .is_some_and(|t| t.token_kind() == TokenKind::EOF)
    {
        p.record_comments(eof_tid, 0);
    }
    enum Work {
        Val(NodeId, NodeRole, Option<TokenId>),
        Member(NodeId),
        Close(NodeId, NodeKind),
    }
    let mut stack = vec![Work::Val(root_val, NodeRole::Value, None)];
    while let Some(item) = stack.pop() {
        let act = match item {
            Work::Close(nid, kind) => {
                let off = tree
                    .last_token(nid)
                    .and_then(|t| tree.token(t))
                    .map_or(0, |t| u64::from(t.span.offset()));
                let (r, a) = p.sink.on_close(p.regs, off, kind);
                p.regs = r;
                a
            }
            Work::Member(mn) => {
                let (kt, vn) = (
                    member_key_token(tree, mn).ok_or(EditError::InvalidTarget)?,
                    entry_value_node(tree, mn).ok_or(EditError::InvalidTarget)?,
                );
                let ki = p.prov.len() as u32;
                p.record_comments(kt, ki);
                if let Some(col) = tree.children_of(mn).get(1).and_then(|c| c.as_token()) {
                    p.record_comments(col, ki);
                }
                let a = p.emit_str(kt, NodeRole::Key, ki)?;
                p.prov.push(TapeProvenance::Direct(ChildId::token(kt)?));
                let comma = DelimitedFlow::item_comma_token(tree, mn);
                stack.push(Work::Val(vn, NodeRole::Value, comma));
                a
            }
            Work::Val(nid, role, comma_tok) => {
                let kind = tree
                    .node(nid)
                    .ok_or(EditError::InvalidTarget)?
                    .syntax_kind();
                let ti = p.prov.len() as u32;
                if let Some(ct) = comma_tok {
                    p.record_comments(ct, ti);
                }
                match kind {
                    SyntaxKind::OBJECT | SyntaxKind::ARRAY => {
                        let is_obj = kind == SyntaxKind::OBJECT;
                        let nk = if is_obj {
                            NodeKind::Object
                        } else {
                            NodeKind::Array
                        };
                        let lo = tree
                            .first_token(nid)
                            .and_then(|t| tree.token(t))
                            .map_or(0, |t| u64::from(t.span.offset()));
                        for t in [tree.first_token(nid), tree.last_token(nid)]
                            .into_iter()
                            .flatten()
                        {
                            p.record_comments(t, ti);
                        }
                        let (r, a) = p.sink.on_open(p.regs, lo, nk, role);
                        p.regs = r;
                        p.prov.push(TapeProvenance::Direct(ChildId::node(nid)?));
                        stack.push(Work::Close(nid, nk));
                        for &c in tree.children_of(nid).iter().rev() {
                            let Some(cn) = c.as_node() else { continue };
                            let ck = tree.node(cn).map(|n| n.syntax_kind());
                            if is_obj && ck == Some(SyntaxKind::MEMBER) {
                                stack.push(Work::Member(cn));
                            } else if !is_obj
                                && ck == Some(SyntaxKind::ITEM)
                                && let Some(vn) = entry_value_node(tree, cn)
                            {
                                let comma = DelimitedFlow::item_comma_token(tree, cn);
                                stack.push(Work::Val(vn, NodeRole::Value, comma));
                            }
                        }
                        a
                    }
                    SyntaxKind::SCALAR => {
                        let tid = tree.first_token(nid).ok_or(EditError::InvalidTarget)?;
                        let tok = tree.token(tid).ok_or(EditError::InvalidTarget)?;
                        p.record_comments(tid, ti);
                        let a = match tok.token_kind() {
                            TokenKind::STRING | TokenKind::IDENT => p.emit_str(tid, role, ti)?,
                            TokenKind::NUMBER => p.emit_num(tid, role, ti)?,
                            TokenKind::NULL | TokenKind::BOOL => {
                                let raw = tree.token_bytes(tid);
                                let nk = match raw {
                                    b"true" => NodeKind::True,
                                    b"false" => NodeKind::False,
                                    _ => NodeKind::Null,
                                };
                                let (r, a) = if !tok.span.is_synth() {
                                    p.sink.on_scalar(
                                        p.regs,
                                        u64::from(tok.span.offset()),
                                        raw.len() as u32,
                                        nk,
                                        role,
                                        0,
                                    )
                                } else {
                                    p.sink.on_scalar_bytes(p.regs, raw, nk, role, 0)
                                };
                                p.regs = r;
                                a
                            }
                            _ => return Err(EditError::InvalidTarget),
                        };
                        p.prov.push(TapeProvenance::Direct(ChildId::node(nid)?));
                        a
                    }
                    _ => return Err(EditError::InvalidTarget),
                }
            }
        };
        if act != SinkAction::Continue {
            p.sink.finish_regs(p.regs);
            return Err(EditError::InvalidResult);
        }
    }
    p.sink.finish_regs(p.regs);
    let root_close = tree
        .last_token(root_val)
        .and_then(|t| tree.token(t))
        .map_or(0, |t| t.span.end() as u64);
    let tape = p
        .sink
        .finish(root_close)
        .map_err(|_| EditError::InvalidResult)?;
    let opt_facts = (!p.facts.is_empty()).then(|| {
        p.facts.finalize();
        p.facts
    });
    Ok((tape, opt_facts, p.prov))
}
