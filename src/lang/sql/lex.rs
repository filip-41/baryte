//! Zero-panic SQL lexer supporting standard SQL literals, quoted identifiers, `$param`
//! placeholders, `~lang{...}` embeds, `--` line comments, and nested `/* ... */` comments.

use alloc::string::String;
use alloc::vec::Vec;

use crate::lang::CompileErrorKind;

use super::SqlError;

#[derive(Debug, Clone, PartialEq)]
pub(super) enum Tok {
    Ident(String),
    QuotedIdent(String),
    Str(String),
    Int(i64),
    BigInt(u64),
    Float(f64),
    Param(String),
    Embed { lang: String, body: String },
    LParen,
    RParen,
    LBracket,
    RBracket,
    Comma,
    Dot,
    Semicolon,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Concat,
    DoubleColon,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Eof,
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct Token {
    pub kind: Tok,
    pub offset: usize,
}

pub(super) fn tokenize(src: &str) -> Result<Vec<Token>, SqlError> {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut out = Vec::new();

    while i < n {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // `--` line comment
        if b == b'-' && i + 1 < n && bytes[i + 1] == b'-' {
            i += 2;
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // `/* ... */` nested block comment
        if b == b'/' && i + 1 < n && bytes[i + 1] == b'*' {
            let start = i;
            i += 2;
            let mut depth = 1usize;
            while i < n && depth > 0 {
                if i + 1 < n && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if i + 1 < n && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            if depth != 0 {
                return Err(SqlError::new(
                    start,
                    CompileErrorKind::Syntax,
                    "unterminated block comment",
                ));
            }
            continue;
        }
        let start = i;
        // `~lang{...}` embed literal
        if b == b'~' {
            i += 1;
            let lstart = i;
            while i < n
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'-')
            {
                i += 1;
            }
            let lang = String::from(&src[lstart..i]);
            if lang.is_empty() || i >= n || bytes[i] != b'{' {
                return Err(SqlError::new(
                    start,
                    CompileErrorKind::Syntax,
                    "expected ~lang{...} embed expression",
                ));
            }
            i += 1; // skip '{'
            let bstart = i;
            let mut depth = 1usize;
            while i < n && depth > 0 {
                match bytes[i] {
                    b'{' => depth += 1,
                    b'}' => depth -= 1,
                    b'\'' | b'"' => {
                        let q = bytes[i];
                        i += 1;
                        while i < n && bytes[i] != q {
                            if bytes[i] == b'\\' && i + 1 < n {
                                i += 2;
                            } else {
                                i += 1;
                            }
                        }
                    }
                    _ => {}
                }
                if depth > 0 {
                    i += 1;
                }
            }
            if depth != 0 {
                return Err(SqlError::new(
                    start,
                    CompileErrorKind::Syntax,
                    "unterminated ~lang{...} embed",
                ));
            }
            let body = String::from(&src[bstart..i]);
            i += 1; // skip '}'
            out.push(Token {
                kind: Tok::Embed { lang, body },
                offset: start,
            });
            continue;
        }
        // Single-quoted string literal (`''` escapes a quote)
        if b == b'\'' {
            i += 1;
            let mut s = String::new();
            let mut closed = false;
            while i < n {
                if bytes[i] == b'\'' {
                    if i + 1 < n && bytes[i + 1] == b'\'' {
                        s.push('\'');
                        i += 2;
                    } else {
                        i += 1;
                        closed = true;
                        break;
                    }
                } else {
                    let ch = src[i..].chars().next().unwrap();
                    s.push(ch);
                    i += ch.len_utf8();
                }
            }
            if !closed {
                return Err(SqlError::new(
                    start,
                    CompileErrorKind::Syntax,
                    "unterminated string literal",
                ));
            }
            out.push(Token {
                kind: Tok::Str(s),
                offset: start,
            });
            continue;
        }
        // Double-quoted or backtick-quoted identifier
        if b == b'"' || b == b'`' {
            let q = b;
            i += 1;
            let mut s = String::new();
            let mut closed = false;
            while i < n {
                if bytes[i] == q {
                    if i + 1 < n && bytes[i + 1] == q {
                        s.push(q as char);
                        i += 2;
                    } else {
                        i += 1;
                        closed = true;
                        break;
                    }
                } else {
                    let ch = src[i..].chars().next().unwrap();
                    s.push(ch);
                    i += ch.len_utf8();
                }
            }
            if !closed {
                return Err(SqlError::new(
                    start,
                    CompileErrorKind::Syntax,
                    "unterminated quoted identifier",
                ));
            }
            out.push(Token {
                kind: Tok::QuotedIdent(s),
                offset: start,
            });
            continue;
        }
        // `$` primary input placeholder OR `$param` / `$1` parameter
        if b == b'$' {
            i += 1;
            let pstart = i;
            while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            if i == pstart {
                out.push(Token {
                    kind: Tok::Ident(String::from("$")),
                    offset: start,
                });
            } else {
                out.push(Token {
                    kind: Tok::Param(String::from(&src[pstart..i])),
                    offset: start,
                });
            }
            continue;
        }
        // Numeric literal (int, hex, float, scientific)
        if b.is_ascii_digit() || (b == b'.' && i + 1 < n && bytes[i + 1].is_ascii_digit()) {
            if b == b'0' && i + 1 < n && matches!(bytes[i + 1], b'x' | b'X') {
                i += 2;
                let hstart = i;
                while i < n && bytes[i].is_ascii_hexdigit() {
                    i += 1;
                }
                let val = i64::from_str_radix(&src[hstart..i], 16).map_err(|_| {
                    SqlError::new(
                        start,
                        CompileErrorKind::Syntax,
                        "invalid hex integer literal",
                    )
                })?;
                out.push(Token {
                    kind: Tok::Int(val),
                    offset: start,
                });
                continue;
            }
            let mut is_float = false;
            while i < n && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i < n && bytes[i] == b'.' && (i + 1 >= n || bytes[i + 1] != b'.') {
                is_float = true;
                i += 1;
                while i < n && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
            if i < n && matches!(bytes[i], b'e' | b'E') {
                is_float = true;
                i += 1;
                if i < n && matches!(bytes[i], b'+' | b'-') {
                    i += 1;
                }
                let estart = i;
                while i < n && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                if i == estart {
                    return Err(SqlError::new(
                        start,
                        CompileErrorKind::Syntax,
                        "invalid exponent in numeric literal",
                    ));
                }
            }
            let text = &src[start..i];
            if is_float {
                let f: f64 = text.parse().map_err(|_| {
                    SqlError::new(start, CompileErrorKind::Syntax, "invalid float literal")
                })?;
                out.push(Token {
                    kind: Tok::Float(f),
                    offset: start,
                });
            } else if let Ok(v) = text.parse::<i64>() {
                out.push(Token {
                    kind: Tok::Int(v),
                    offset: start,
                });
            } else if let Ok(u) = text.parse::<u64>() {
                out.push(Token {
                    kind: Tok::BigInt(u),
                    offset: start,
                });
            } else {
                let f: f64 = text.parse().map_err(|_| {
                    SqlError::new(start, CompileErrorKind::Syntax, "invalid numeric literal")
                })?;
                out.push(Token {
                    kind: Tok::Float(f),
                    offset: start,
                });
            }
            continue;
        }
        // Unquoted identifier / keyword
        if b.is_ascii_alphabetic() || b == b'_' {
            i += 1;
            while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            out.push(Token {
                kind: Tok::Ident(String::from(&src[start..i])),
                offset: start,
            });
            continue;
        }
        // Two-char & single-char punctuation/operators
        let two = (b, bytes.get(i + 1).copied().unwrap_or(0));
        let tok = match two {
            (b'|', b'|') => {
                i += 2;
                Tok::Concat
            }
            (b':', b':') => {
                i += 2;
                Tok::DoubleColon
            }
            (b'!', b'=') | (b'<', b'>') => {
                i += 2;
                Tok::Ne
            }
            (b'<', b'=') => {
                i += 2;
                Tok::Le
            }
            (b'>', b'=') => {
                i += 2;
                Tok::Ge
            }
            (b'=', b'=') => {
                i += 2;
                Tok::Eq
            }
            _ => {
                i += 1;
                match b {
                    b'(' => Tok::LParen,
                    b')' => Tok::RParen,
                    b'[' => Tok::LBracket,
                    b']' => Tok::RBracket,
                    b',' => Tok::Comma,
                    b'.' => Tok::Dot,
                    b';' => Tok::Semicolon,
                    b'+' => Tok::Plus,
                    b'-' => Tok::Minus,
                    b'*' => Tok::Star,
                    b'/' => Tok::Slash,
                    b'%' => Tok::Percent,
                    b'=' => Tok::Eq,
                    b'<' => Tok::Lt,
                    b'>' => Tok::Gt,
                    _ => {
                        return Err(SqlError::new(
                            start,
                            CompileErrorKind::Syntax,
                            alloc::format!("unexpected character '{}'", b as char),
                        ));
                    }
                }
            }
        };
        out.push(Token {
            kind: tok,
            offset: start,
        });
    }
    out.push(Token {
        kind: Tok::Eof,
        offset: n,
    });
    Ok(out)
}
