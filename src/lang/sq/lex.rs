//! Single-pass UTF-8 lexer for `sq` (`no_std + alloc`, zero `unsafe`).

#![forbid(unsafe_code)]

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::ir::EmbedMode;
use crate::lang::{EmbedScanErrKind, hex_nib, scan_embed};

use super::ast::Span;
use super::{SqError, SqErrorKind};

/// Raw chunk of an interpolated `f"..."` / `f'...'` string token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum RawFStrPart {
    Lit(String),
    Expr { src: String, offset: usize },
}

/// Single lexical token produced by [`tokenize`].
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Token {
    pub kind: TokKind,
    pub span: Span,
    /// `true` when at least one `\n` occurred in trivia immediately preceding this token.
    pub newline_before: bool,
    /// `true` when zero whitespace/comments occurred immediately before this token.
    pub adjacent: bool,
}

/// Token discriminant.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum TokKind {
    Int(i64),
    BigInt(String),
    Float(f64),
    Str(String),
    FStr(Vec<RawFStrPart>),
    Regex {
        body: String,
        flags: String,
    },
    Glob(String),
    Peg {
        body: String,
        raw: bool,
    },
    StructPatPrefix, // `~p{`
    Embed {
        lang: String,
        target: Option<String>,
        target_offset: usize,
        mode: EmbedMode,
        raw: bool,
        body: String,
    },
    Ident(String),
    LParen,
    RParen,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
    Comma,
    Semi,
    Colon,
    Dot,
    QDot,      // ?.
    QBracket,  // ?[
    DotAt,     // .@
    DotAmp,    // .&
    DotDotDot, // ...
    Arrow,     // ->
    QQ,        // ??
    Question,  // ?
    Pipe,      // |
    At,        // @
    Amp,       // &
    Eq,        // =
    EqEq,      // ==
    BangEq,    // !=
    Lt,        // <
    Le,        // <=
    Gt,        // >
    Ge,        // >=
    Plus,      // +
    Minus,     // -
    Star,      // *
    Slash,     // /
    Percent,   // %
    Eof,
}

const HARD_KW: &str = "absent and def elif else false for group if in input is let match not null or same then true where with yield";
const CTX_KW: &str = "order limit offset by into on before after join left_join right_join full_join semi_join anti_join shape source import include as update check nulls asc desc from to set drop rename insert append prepend move merge assert warn over partition rows range groups between unbounded preceding following current row exclude ties no others ignore respect rollup cube grouping_sets";

/// Hard keywords reserved in expression positions (usable after `.` and as object/shape keys).
pub(crate) fn is_hard_keyword(s: &str) -> bool {
    HARD_KW.split(' ').any(|k| k == s)
}

/// Contextual keywords (clause heads, declarations, update/check verbs).
pub(crate) fn is_contextual_keyword(s: &str) -> bool {
    CTX_KW.split(' ').any(|k| k == s)
}

/// Tokenizes `src` into a token vector ending with [`TokKind::Eof`].
pub(crate) fn tokenize(src: &str, file: &str, max_depth: usize) -> Result<Vec<Token>, SqError> {
    Lexer {
        src,
        bytes: src.as_bytes(),
        file,
        i: 0,
        max_depth,
    }
    .run()
}

struct Lexer<'a> {
    src: &'a str,
    bytes: &'a [u8],
    file: &'a str,
    i: usize,
    max_depth: usize,
}

impl<'a> Lexer<'a> {
    #[inline]
    fn err(&self, off: usize, msg: impl Into<String>) -> SqError {
        SqError::at(self.src, self.file, off, SqErrorKind::Syntax, msg)
    }

    #[inline]
    fn peek(&self, delta: usize) -> Option<u8> {
        self.bytes.get(self.i + delta).copied()
    }

    #[inline]
    fn push_char(&mut self, out: &mut String) {
        let ch = self.src[self.i..].chars().next().unwrap();
        out.push(ch);
        self.i += ch.len_utf8();
    }

    #[inline]
    fn eat_digits(&mut self) {
        while self.peek(0).is_some_and(|c| c.is_ascii_digit()) {
            self.i += 1;
        }
    }

    fn run(&mut self) -> Result<Vec<Token>, SqError> {
        let n = self.bytes.len();
        let mut tokens = Vec::with_capacity(n / 4 + 8);
        while self.i < n {
            let trivia_start = self.i;
            let mut newline_before = false;
            while let Some(b) = self.peek(0) {
                match b {
                    b' ' | b'\t' | b'\r' => self.i += 1,
                    b'\n' => {
                        newline_before = true;
                        self.i += 1;
                    }
                    b'#' => {
                        while self.peek(0).is_some_and(|c| c != b'\n') {
                            self.i += 1;
                        }
                    }
                    _ => break,
                }
            }
            if self.i >= n {
                break;
            }
            let (adjacent, start) = (self.i == trivia_start, self.i);
            let kind = self.next_token(start)?;
            tokens.push(Token {
                kind,
                span: Span::new(start, self.i),
                newline_before,
                adjacent,
            });
        }
        tokens.push(Token {
            kind: TokKind::Eof,
            span: Span::new(n, n),
            newline_before: true,
            adjacent: false,
        });
        Ok(tokens)
    }

    fn next_token(&mut self, start: usize) -> Result<TokKind, SqError> {
        use TokKind as T;
        let (b, b1, b2) = (self.bytes[self.i], self.peek(1), self.peek(2));
        match (b, b1, b2) {
            (b'|', Some(b'>'), _) => Err(self.err(
                start,
                "'|>' pipe operator is not supported in sq; use nested calls or 'for' blocks",
            )),
            (b'f', Some(q @ (b'"' | b'\'')), _) => {
                self.i += 2;
                Ok(T::FStr(self.lex_fstring(q, start)?))
            }
            (b'~', _, _) => self.lex_tilde(),
            (q @ (b'"' | b'\''), _, _) => {
                self.i += 1;
                Ok(T::Str(self.lex_string(q, start)?))
            }
            (c, _, _) if c.is_ascii_digit() => self.lex_number(),
            (c, _, _) if c.is_ascii_alphabetic() || c == b'_' => {
                self.i += 1;
                while self
                    .peek(0)
                    .is_some_and(|x| x.is_ascii_alphanumeric() || x == b'_')
                {
                    self.i += 1;
                }
                Ok(T::Ident(String::from(&self.src[start..self.i])))
            }
            _ => {
                let (kind, len) = match (b, b1, b2) {
                    (b'.', Some(b'.'), Some(b'.')) => (T::DotDotDot, 3),
                    (b'.', Some(b'@'), _) => (T::DotAt, 2),
                    (b'.', Some(b'&'), _) => (T::DotAmp, 2),
                    (b'?', Some(b'?'), _) => (T::QQ, 2),
                    (b'?', Some(b'.'), _) => (T::QDot, 2),
                    (b'?', Some(b'['), _) => (T::QBracket, 2),
                    (b'-', Some(b'>'), _) => (T::Arrow, 2),
                    (b'=', Some(b'='), _) => (T::EqEq, 2),
                    (b'!', Some(b'='), _) => (T::BangEq, 2),
                    (b'<', Some(b'='), _) => (T::Le, 2),
                    (b'>', Some(b'='), _) => (T::Ge, 2),
                    (b'!', _, _) => {
                        return Err(self.err(
                            start,
                            "unexpected '!'; use 'not' for boolean negation or '!=' for inequality",
                        ));
                    }
                    (b'(', _, _) => (T::LParen, 1),
                    (b')', _, _) => (T::RParen, 1),
                    (b'[', _, _) => (T::LBracket, 1),
                    (b']', _, _) => (T::RBracket, 1),
                    (b'{', _, _) => (T::LBrace, 1),
                    (b'}', _, _) => (T::RBrace, 1),
                    (b',', _, _) => (T::Comma, 1),
                    (b';', _, _) => (T::Semi, 1),
                    (b':', _, _) => (T::Colon, 1),
                    (b'.', _, _) => (T::Dot, 1),
                    (b'?', _, _) => (T::Question, 1),
                    (b'|', _, _) => (T::Pipe, 1),
                    (b'@', _, _) => (T::At, 1),
                    (b'&', _, _) => (T::Amp, 1),
                    (b'=', _, _) => (T::Eq, 1),
                    (b'<', _, _) => (T::Lt, 1),
                    (b'>', _, _) => (T::Gt, 1),
                    (b'+', _, _) => (T::Plus, 1),
                    (b'-', _, _) => (T::Minus, 1),
                    (b'*', _, _) => (T::Star, 1),
                    (b'/', _, _) => (T::Slash, 1),
                    (b'%', _, _) => (T::Percent, 1),
                    _ => {
                        let ch = self.src[start..].chars().next().unwrap_or('?');
                        return Err(self.err(start, format!("unexpected character '{ch}'")));
                    }
                };
                self.i += len;
                Ok(kind)
            }
        }
    }

    fn lex_string(&mut self, quote: u8, start: usize) -> Result<String, SqError> {
        let mut out = String::new();
        while let Some(b) = self.peek(0) {
            if b == quote {
                if quote == b'\'' && self.peek(1) == Some(b'\'') {
                    out.push('\'');
                    self.i += 2;
                    continue;
                }
                self.i += 1;
                return Ok(out);
            }
            if quote == b'"' && b == b'\\' {
                self.i += 1;
                self.decode_dquote_escape(&mut out)?;
            } else {
                self.push_char(&mut out);
            }
        }
        let kind = if quote == b'\'' { "single" } else { "double" };
        Err(self.err(start, format!("unterminated {kind}-quoted string literal")))
    }

    fn decode_u4(&mut self) -> Result<u16, SqError> {
        if self.i + 4 > self.bytes.len() {
            return Err(self.err(self.i, "incomplete \\uXXXX escape"));
        }
        let mut v = 0u16;
        for k in 0..4 {
            let d = hex_nib(self.bytes[self.i + k])
                .ok_or_else(|| self.err(self.i + k, "invalid hex digit in \\uXXXX escape"))?;
            v = (v << 4) | u16::from(d);
        }
        self.i += 4;
        Ok(v)
    }

    fn decode_dquote_escape(&mut self, out: &mut String) -> Result<(), SqError> {
        let pos = self.i;
        let c = self
            .peek(0)
            .ok_or_else(|| self.err(pos, "unterminated escape sequence"))?;
        self.i += 1;
        let ch = match c {
            b'"' => '"',
            b'\\' => '\\',
            b'/' => '/',
            b'b' => '\u{0008}',
            b'f' => '\u{000c}',
            b'n' => '\n',
            b'r' => '\r',
            b't' => '\t',
            b'u' => {
                let hi = self.decode_u4()?;
                if (0xD800..=0xDBFF).contains(&hi) {
                    if self.peek(0) != Some(b'\\') || self.peek(1) != Some(b'u') {
                        return Err(
                            self.err(pos, "unpaired UTF-16 high surrogate in \\uXXXX escape")
                        );
                    }
                    self.i += 2;
                    let lo = self.decode_u4()?;
                    if !(0xDC00..=0xDFFF).contains(&lo) {
                        return Err(self.err(pos, "invalid UTF-16 low surrogate in \\uXXXX escape"));
                    }
                    let cp = 0x10000 + ((u32::from(hi - 0xD800) << 10) | u32::from(lo - 0xDC00));
                    char::from_u32(cp).unwrap_or('\u{FFFD}')
                } else {
                    char::from_u32(u32::from(hi)).ok_or_else(|| {
                        self.err(pos, "unpaired UTF-16 surrogate in \\uXXXX escape")
                    })?
                }
            }
            _ => return Err(self.err(pos, format!("invalid string escape '\\{}'", c as char))),
        };
        out.push(ch);
        Ok(())
    }

    fn lex_fstring(&mut self, quote: u8, start: usize) -> Result<Vec<RawFStrPart>, SqError> {
        let (mut parts, mut lit) = (Vec::new(), String::new());
        while let Some(b) = self.peek(0) {
            if b == quote {
                if quote == b'\'' && self.peek(1) == Some(b'\'') {
                    lit.push('\'');
                    self.i += 2;
                    continue;
                }
                self.i += 1;
                if !lit.is_empty() {
                    parts.push(RawFStrPart::Lit(lit));
                }
                return Ok(parts);
            }
            if quote == b'"' && b == b'\\' {
                self.i += 1;
                self.decode_dquote_escape(&mut lit)?;
            } else if matches!(b, b'{' | b'}') && self.peek(1) == Some(b) {
                lit.push(b as char);
                self.i += 2;
            } else if b == b'}' {
                return Err(self.err(
                    self.i,
                    "unescaped '}' in f-string (use '}}' for a literal brace)",
                ));
            } else if b == b'{' {
                if !lit.is_empty() {
                    parts.push(RawFStrPart::Lit(core::mem::take(&mut lit)));
                }
                self.i += 1;
                let es = self.i;
                self.scan_interp_braces(es)?;
                let expr_src = String::from(&self.src[es..self.i]);
                if expr_src.trim().is_empty() {
                    return Err(self.err(es, "empty interpolation '{}' in f-string"));
                }
                parts.push(RawFStrPart::Expr {
                    src: expr_src,
                    offset: es,
                });
                self.i += 1;
            } else {
                self.push_char(&mut lit);
            }
        }
        Err(self.err(start, "unterminated f-string literal"))
    }

    fn scan_interp_braces(&mut self, start: usize) -> Result<(), SqError> {
        let mut depth = 1usize;
        while let Some(b) = self.peek(0) {
            match b {
                b'{' => {
                    depth += 1;
                    self.i += 1;
                }
                b'}' if depth == 1 => return Ok(()),
                b'}' => {
                    depth -= 1;
                    self.i += 1;
                }
                q @ (b'\'' | b'"') => {
                    self.i += 1;
                    while let Some(c) = self.peek(0) {
                        self.i += 1;
                        if q == b'"' && c == b'\\' && self.i < self.bytes.len() {
                            self.i += 1;
                        } else if c == q && !(q == b'\'' && self.peek(0) == Some(b'\'')) {
                            break;
                        } else if c == q {
                            self.i += 1;
                        }
                    }
                }
                _ => self.i += 1,
            }
        }
        Err(self.err(start, "unterminated '{...}' interpolation in f-string"))
    }

    fn lex_number(&mut self) -> Result<TokKind, SqError> {
        let start = self.i;
        self.eat_digits();
        if self.bytes[start] == b'0' && self.i - start > 1 {
            return Err(self.err(start, "leading zeros are not allowed in numeric literals"));
        }
        let mut is_float = false;
        if self.peek(0) == Some(b'.') && self.peek(1).is_some_and(|c| c.is_ascii_digit()) {
            is_float = true;
            self.i += 1;
            self.eat_digits();
        }
        if matches!(self.peek(0), Some(b'e' | b'E')) {
            is_float = true;
            self.i += 1;
            self.i += usize::from(matches!(self.peek(0), Some(b'+' | b'-')));
            let dstart = self.i;
            self.eat_digits();
            if self.i == dstart {
                return Err(self.err(start, "invalid exponent in numeric literal"));
            }
        }
        let text = &self.src[start..self.i];
        if is_float {
            let f: f64 = text
                .parse()
                .map_err(|_| self.err(start, "invalid float literal"))?;
            if !f.is_finite() {
                return Err(self.err(start, "non-finite float literal"));
            }
            Ok(TokKind::Float(f))
        } else {
            Ok(text
                .parse::<i64>()
                .map_or_else(|_| TokKind::BigInt(String::from(text)), TokKind::Int))
        }
    }

    fn lex_tilde(&mut self) -> Result<TokKind, SqError> {
        let start = self.i;
        match (self.peek(1), self.peek(2)) {
            (Some(kind @ (b'r' | b'g')), Some(b'/')) => {
                self.i += 3;
                let (mut body, mut in_class, mut closed) = (String::new(), false, false);
                while let Some(b) = self.peek(0) {
                    if b == b'\\' && self.peek(1).is_some() {
                        if self.peek(1) == Some(b'/') {
                            body.push('/');
                            self.i += 2;
                        } else if kind == b'r' {
                            body.push('\\');
                            self.i += 1;
                            self.push_char(&mut body);
                        } else {
                            self.push_char(&mut body);
                        }
                        continue;
                    }
                    if b == b'/' && !in_class {
                        self.i += 1;
                        closed = true;
                        break;
                    }
                    if kind == b'r' {
                        in_class = if b == b'[' {
                            true
                        } else if b == b']' {
                            false
                        } else {
                            in_class
                        };
                    }
                    self.push_char(&mut body);
                }
                if !closed {
                    let msg = if kind == b'r' {
                        "unterminated ~r/.../ regex literal"
                    } else {
                        "unterminated ~g/.../ glob literal"
                    };
                    return Err(self.err(start, msg));
                }
                if kind == b'g' {
                    return Ok(TokKind::Glob(body));
                }
                let fstart = self.i;
                while let Some(f) = self.peek(0).filter(u8::is_ascii_alphabetic) {
                    if !matches!(f, b'i' | b'm' | b's' | b'x') {
                        return Err(self.err(
                            self.i,
                            format!(
                                "unknown regex flag '{}'; valid flags are i, m, s, x",
                                f as char
                            ),
                        ));
                    }
                    self.i += 1;
                }
                Ok(TokKind::Regex {
                    body,
                    flags: String::from(&self.src[fstart..self.i]),
                })
            }
            (Some(b'p'), Some(b'{')) => {
                self.i += 3;
                Ok(TokKind::StructPatPrefix)
            }
            _ => {
                let is_peg = self.src[start..].starts_with("~peg")
                    && matches!(self.peek(4), Some(b'{' | b'#'));
                let sc = scan_embed(self.src, start, self.max_depth).map_err(|e| {
                    let k = match e.kind {
                        EmbedScanErrKind::FormatTag | EmbedScanErrKind::BadMode => {
                            SqErrorKind::Embed
                        }
                        EmbedScanErrKind::Depth => SqErrorKind::Depth,
                        EmbedScanErrKind::Syntax => SqErrorKind::Syntax,
                    };
                    SqError::at(self.src, self.file, e.offset, k, e.message)
                })?;
                self.i = sc.next_pos;
                if is_peg {
                    Ok(TokKind::Peg {
                        body: sc.body,
                        raw: sc.raw,
                    })
                } else {
                    Ok(TokKind::Embed {
                        lang: sc.lang,
                        target: sc.target_expr,
                        target_offset: sc.target_offset,
                        mode: sc.mode,
                        raw: sc.raw,
                        body: sc.body,
                    })
                }
            }
        }
    }
}
