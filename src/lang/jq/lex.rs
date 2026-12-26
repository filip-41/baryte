//! Full jq 1.8.2 lexer with UTF-8 BOM stripping, `\`-continued `#` comments, nested string
//! interpolation `"\(expr)"`, `@format`, `.@fact`/`.&attr`, and `~lang{...}` / `~lang#{...}#`.

use alloc::string::String;
use alloc::vec::Vec;

use crate::ir::EmbedMode;
use crate::lang::{EmbedScanErrKind, hex_nib, scan_embed};

use super::{JqError, JqErrorKind};

/// Lexer token with starting byte offset.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Token {
    pub kind: Tok,
    pub offset: usize,
    pub end: usize,
}

/// Token discriminant.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Tok {
    LParen,
    RParen,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
    Pipe,
    Comma,
    Semi,
    Colon,
    Dot,
    DotDot,
    Question,
    Alt,        // //
    AltPattern, // ?//
    Assign,     // =
    UpdatePipe, // |=
    UpdateAdd,  // +=
    UpdateSub,  // -=
    UpdateMul,  // *=
    UpdateDiv,  // /=
    UpdateMod,  // %=
    UpdateAlt,  // //=
    Eq,         // ==
    Ne,         // !=
    Lt,         // <
    Le,         // <=
    Gt,         // >
    Ge,         // >=
    Plus,       // +
    Minus,      // -
    Star,       // *
    Slash,      // /
    Percent,    // %
    As,
    Def,
    If,
    Then,
    Elif,
    Else,
    End,
    And,
    Or,
    Reduce,
    Foreach,
    Try,
    Catch,
    Label,
    Break,
    Import,
    Include,
    Module,
    True,
    False,
    Null,
    Int(i64),
    BigInt(String),
    Float(f64),
    Str(String),
    StrStart(String),
    StrMid(String),
    StrEnd(String),
    Ident(String),
    Field(String),
    FactField(String),
    FactDynOpen,
    AttrField(String),
    AttrDynOpen,
    Var(String),
    Loc,
    Format(String),
    Embed {
        lang: String,
        body: String,
        mode: EmbedMode,
        raw: bool,
    },
    Eof,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LexMode {
    Interp { paren_depth: usize },
}

#[inline]
fn push_tok(out: &mut Vec<Token>, kind: Tok, offset: usize, end: usize) {
    out.push(Token { kind, offset, end });
}

#[inline]
fn syn_err(src: &str, file: &str, off: usize, msg: impl Into<String>) -> JqError {
    JqError::at(src, file, off, JqErrorKind::Syntax, msg)
}

#[inline]
fn scan_while(bytes: &[u8], i: &mut usize, pred: impl Fn(u8) -> bool) {
    while *i < bytes.len() && pred(bytes[*i]) {
        *i += 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn interp_piece(
    src: &str,
    file: &str,
    i: &mut usize,
    start: usize,
    modes: &mut Vec<LexMode>,
    max_depth: usize,
    on_cont: fn(String) -> Tok,
    on_end: fn(String) -> Tok,
) -> Result<Tok, JqError> {
    let (piece, continued) = lex_string_piece(src, file, i, start)?;
    if continued {
        if modes.len() >= max_depth {
            return Err(JqError::at(
                src,
                file,
                start,
                JqErrorKind::Depth,
                "string interpolation nesting limit exceeded",
            ));
        }
        modes.push(LexMode::Interp { paren_depth: 0 });
        Ok(on_cont(piece))
    } else {
        Ok(on_end(piece))
    }
}

pub(crate) fn lex(src: &str, file: &str, max_depth: usize) -> Result<Vec<Token>, JqError> {
    let bytes = src.as_bytes();
    let mut i = if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
        3
    } else {
        0
    };
    let mut out = Vec::with_capacity((bytes.len() / 3).max(8));
    let mut modes: Vec<LexMode> = Vec::new();

    while i < bytes.len() {
        if bytes[i].is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if bytes[i] == b'#' {
            i += 1;
            while i < bytes.len() {
                match (
                    bytes[i],
                    bytes.get(i + 1).copied(),
                    bytes.get(i + 2).copied(),
                ) {
                    (b'\n', _, _) => {
                        i += 1;
                        break;
                    }
                    (b'\r', Some(b'\n'), _) => {
                        i += 2;
                        break;
                    }
                    (b'\\', Some(b'\\' | b'\n'), _) => i += 2,
                    (b'\\', Some(b'\r'), Some(b'\n')) => i += 3,
                    _ => i += 1,
                }
            }
            continue;
        }

        let start = i;
        let b = bytes[i];
        let next = bytes.get(i + 1).copied().unwrap_or(0);
        let after = bytes.get(i + 2).copied().unwrap_or(0);

        // Handle interpolation closing `)` -> resume string literal.
        if b == b')'
            && let Some(LexMode::Interp { paren_depth }) = modes.last_mut()
        {
            i += 1;
            let kind = if *paren_depth == 0 {
                modes.pop();
                interp_piece(
                    src,
                    file,
                    &mut i,
                    start,
                    &mut modes,
                    max_depth,
                    Tok::StrMid,
                    Tok::StrEnd,
                )?
            } else {
                *paren_depth -= 1;
                Tok::RParen
            };
            push_tok(&mut out, kind, start, i);
            continue;
        }
        if b == b'('
            && let Some(LexMode::Interp { paren_depth }) = modes.last_mut()
        {
            *paren_depth += 1;
            i += 1;
            push_tok(&mut out, Tok::LParen, start, i);
            continue;
        }

        let kind = if b == b'"' {
            i += 1;
            interp_piece(
                src,
                file,
                &mut i,
                start,
                &mut modes,
                max_depth,
                Tok::StrStart,
                Tok::Str,
            )?
        } else if b.is_ascii_digit() || (b == b'.' && next.is_ascii_digit()) {
            lex_number(src, file, &mut i)?
        } else if b == b'~' && is_ident_start(next) {
            lex_embed(src, file, &mut i, max_depth)?
        } else if b == b'.' {
            lex_dot(src, file, &mut i, start, next, after)?
        } else if b == b'@' && is_ident_cont(next) {
            i += 1;
            let s = i;
            scan_while(bytes, &mut i, is_ident_cont);
            Tok::Format(String::from(&src[s..i]))
        } else if b == b'$' && is_ident_start(next) {
            i += 1;
            let name = take_qualified_ident(src, &mut i);
            if name == "__loc__" {
                Tok::Loc
            } else {
                Tok::Var(name)
            }
        } else if is_ident_start(b) {
            let name = take_qualified_ident(src, &mut i);
            match name.as_str() {
                "as" => Tok::As,
                "def" => Tok::Def,
                "if" => Tok::If,
                "then" => Tok::Then,
                "elif" => Tok::Elif,
                "else" => Tok::Else,
                "end" => Tok::End,
                "and" => Tok::And,
                "or" => Tok::Or,
                "reduce" => Tok::Reduce,
                "foreach" => Tok::Foreach,
                "try" => Tok::Try,
                "catch" => Tok::Catch,
                "label" => Tok::Label,
                "break" => Tok::Break,
                "import" => Tok::Import,
                "include" => Tok::Include,
                "module" => Tok::Module,
                "true" => Tok::True,
                "false" => Tok::False,
                "null" => Tok::Null,
                _ => Tok::Ident(name),
            }
        } else {
            let (tok, len) = match (b, next, after) {
                (b'?', b'/', b'/') => (Tok::AltPattern, 3),
                (b'/', b'/', b'=') => (Tok::UpdateAlt, 3),
                (b'/', b'/', _) => (Tok::Alt, 2),
                (b'|', b'=', _) => (Tok::UpdatePipe, 2),
                (b'+', b'=', _) => (Tok::UpdateAdd, 2),
                (b'-', b'=', _) => (Tok::UpdateSub, 2),
                (b'*', b'=', _) => (Tok::UpdateMul, 2),
                (b'/', b'=', _) => (Tok::UpdateDiv, 2),
                (b'%', b'=', _) => (Tok::UpdateMod, 2),
                (b'=', b'=', _) => (Tok::Eq, 2),
                (b'!', b'=', _) => (Tok::Ne, 2),
                (b'<', b'=', _) => (Tok::Le, 2),
                (b'>', b'=', _) => (Tok::Ge, 2),
                (b'(', _, _) => (Tok::LParen, 1),
                (b')', _, _) => (Tok::RParen, 1),
                (b'[', _, _) => (Tok::LBracket, 1),
                (b']', _, _) => (Tok::RBracket, 1),
                (b'{', _, _) => (Tok::LBrace, 1),
                (b'}', _, _) => (Tok::RBrace, 1),
                (b'|', _, _) => (Tok::Pipe, 1),
                (b',', _, _) => (Tok::Comma, 1),
                (b';', _, _) => (Tok::Semi, 1),
                (b':', _, _) => (Tok::Colon, 1),
                (b'?', _, _) => (Tok::Question, 1),
                (b'=', _, _) => (Tok::Assign, 1),
                (b'+', _, _) => (Tok::Plus, 1),
                (b'-', _, _) => (Tok::Minus, 1),
                (b'*', _, _) => (Tok::Star, 1),
                (b'/', _, _) => (Tok::Slash, 1),
                (b'%', _, _) => (Tok::Percent, 1),
                (b'<', _, _) => (Tok::Lt, 1),
                (b'>', _, _) => (Tok::Gt, 1),
                _ => {
                    return Err(syn_err(
                        src,
                        file,
                        start,
                        alloc::format!(
                            "unexpected character '{}'",
                            src[start..].chars().next().unwrap_or('?')
                        ),
                    ));
                }
            };
            i += len;
            tok
        };
        push_tok(&mut out, kind, start, i);
    }

    if !modes.is_empty() {
        return Err(syn_err(
            src,
            file,
            bytes.len(),
            "unterminated string interpolation",
        ));
    }

    push_tok(&mut out, Tok::Eof, bytes.len(), bytes.len());
    Ok(out)
}

fn lex_dot(
    src: &str,
    file: &str,
    i: &mut usize,
    start: usize,
    next: u8,
    after: u8,
) -> Result<Tok, JqError> {
    let bytes = src.as_bytes();
    if next == b'.' {
        *i += 2;
        return Ok(Tok::DotDot);
    }
    if next == b'@' {
        if after == b'(' {
            *i += 3;
            return Ok(Tok::FactDynOpen);
        }
        if is_ident_cont(after) {
            let mut j = *i + 2;
            scan_while(bytes, &mut j, is_ident_cont);
            let name = &src[*i + 2..j];
            let mut k = j;
            scan_while(bytes, &mut k, |c| c.is_ascii_whitespace());
            if bytes.get(k) == Some(&b'"') {
                *i += 1;
                return Ok(Tok::Dot);
            }
            if !super::is_known_fact(name) {
                return Err(syn_err(
                    src,
                    file,
                    start,
                    alloc::format!("unknown fact .@{name}"),
                ));
            }
            *i = j;
            return Ok(Tok::FactField(String::from(name)));
        }
    }
    if next == b'&' {
        if after == b'[' {
            *i += 3;
            return Ok(Tok::AttrDynOpen);
        }
        if after == b'"' {
            *i += 3;
            let (name, continued) = lex_string_piece(src, file, i, start)?;
            if continued {
                return Err(syn_err(
                    src,
                    file,
                    start,
                    "string interpolation is not allowed in .&\"attr\" (use .&[...])",
                ));
            }
            return Ok(Tok::AttrField(name));
        }
        if is_ident_start(after) {
            *i += 2;
            let s = *i;
            scan_while(bytes, i, |c| is_ident_cont(c) || c == b':' || c == b'-');
            return Ok(Tok::AttrField(String::from(&src[s..*i])));
        }
    }
    if is_ident_start(next) {
        *i += 1;
        let s = *i;
        scan_while(bytes, i, is_ident_cont);
        return Ok(Tok::Field(String::from(&src[s..*i])));
    }
    *i += 1;
    Ok(Tok::Dot)
}

#[inline]
fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

#[inline]
fn is_ident_cont(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn take_qualified_ident(src: &str, i: &mut usize) -> String {
    let bytes = src.as_bytes();
    let start = *i;
    scan_while(bytes, i, is_ident_cont);
    while *i + 2 < bytes.len()
        && bytes[*i] == b':'
        && bytes[*i + 1] == b':'
        && is_ident_start(bytes[*i + 2])
    {
        *i += 2;
        scan_while(bytes, i, is_ident_cont);
    }
    String::from(&src[start..*i])
}

fn lex_number(src: &str, file: &str, i: &mut usize) -> Result<Tok, JqError> {
    let bytes = src.as_bytes();
    let start = *i;
    let mut is_float = false;
    scan_while(bytes, i, |c| c.is_ascii_digit());
    if bytes.get(*i) == Some(&b'.') && bytes.get(*i + 1).is_some_and(u8::is_ascii_digit) {
        is_float = true;
        *i += 1;
        scan_while(bytes, i, |c| c.is_ascii_digit());
    }
    if matches!(bytes.get(*i), Some(b'e' | b'E')) {
        let mut j = *i + 1;
        if matches!(bytes.get(j), Some(b'+' | b'-')) {
            j += 1;
        }
        if bytes.get(j).is_some_and(u8::is_ascii_digit) {
            is_float = true;
            *i = j;
            scan_while(bytes, i, |c| c.is_ascii_digit());
        }
    }
    let text = &src[start..*i];
    if !is_float {
        return Ok(text
            .parse::<i64>()
            .map_or_else(|_| Tok::BigInt(String::from(text)), Tok::Int));
    }
    text.parse::<f64>()
        .map(Tok::Float)
        .map_err(|_| syn_err(src, file, start, "invalid numeric literal"))
}

fn lex_string_piece(
    src: &str,
    file: &str,
    i: &mut usize,
    str_start: usize,
) -> Result<(String, bool), JqError> {
    let bytes = src.as_bytes();
    let mut out = String::new();
    while *i < bytes.len() {
        let b = bytes[*i];
        if b == b'"' {
            *i += 1;
            return Ok((out, false));
        }
        if b < 0x20 {
            return Err(syn_err(
                src,
                file,
                *i,
                "Invalid string: control characters from U+0000 through U+001F must be escaped",
            ));
        }
        if b == b'\\' {
            let esc_off = *i;
            *i += 1;
            let esc = *bytes
                .get(*i)
                .ok_or_else(|| syn_err(src, file, esc_off, "unterminated string escape"))?;
            *i += 1;
            match esc {
                b'(' => return Ok((out, true)),
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'b' => out.push('\x08'),
                b'f' => out.push('\x0C'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'u' => {
                    let u1 = read_hex4(src, file, i, esc_off)?;
                    if (0xD800..=0xDBFF).contains(&u1) {
                        if bytes.get(*i..*i + 2) != Some(b"\\u") {
                            return Err(syn_err(
                                src,
                                file,
                                esc_off,
                                "Invalid \\uXXXX\\uXXXX surrogate pair escape",
                            ));
                        }
                        *i += 2;
                        let u2 = read_hex4(src, file, i, esc_off)?;
                        if !(0xDC00..=0xDFFF).contains(&u2) {
                            return Err(syn_err(
                                src,
                                file,
                                esc_off,
                                "Invalid \\uXXXX\\uXXXX surrogate pair escape",
                            ));
                        }
                        let cp =
                            0x10000 + (((u32::from(u1) - 0xD800) << 10) | (u32::from(u2) - 0xDC00));
                        out.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
                    } else if (0xDC00..=0xDFFF).contains(&u1) {
                        out.push('\u{FFFD}');
                    } else {
                        out.push(char::from_u32(u32::from(u1)).unwrap_or('\u{FFFD}'));
                    }
                }
                other => {
                    return Err(syn_err(
                        src,
                        file,
                        esc_off,
                        alloc::format!("Invalid escape '\\{}'", other as char),
                    ));
                }
            }
            continue;
        }
        let ch = src[*i..]
            .chars()
            .next()
            .ok_or_else(|| syn_err(src, file, *i, "invalid UTF-8 in string"))?;
        out.push(ch);
        *i += ch.len_utf8();
    }
    Err(syn_err(src, file, str_start, "unterminated string literal"))
}

fn read_hex4(src: &str, file: &str, i: &mut usize, err_off: usize) -> Result<u16, JqError> {
    let bytes = src.as_bytes();
    if *i + 4 > bytes.len() {
        return Err(syn_err(src, file, err_off, "Invalid \\uXXXX escape"));
    }
    let mut val = 0u16;
    for k in 0..4 {
        let Some(n) = hex_nib(bytes[*i + k]) else {
            return Err(syn_err(src, file, err_off, "Invalid \\uXXXX escape"));
        };
        val = (val << 4) | u16::from(n);
    }
    *i += 4;
    Ok(val)
}

fn lex_embed(src: &str, file: &str, i: &mut usize, max_depth: usize) -> Result<Tok, JqError> {
    let scanned = scan_embed(src, *i, max_depth).map_err(|e| {
        let kind = match e.kind {
            EmbedScanErrKind::FormatTag | EmbedScanErrKind::BadMode => JqErrorKind::Embed,
            EmbedScanErrKind::Depth => JqErrorKind::Depth,
            EmbedScanErrKind::Syntax => JqErrorKind::Syntax,
        };
        JqError::at(src, file, e.offset, kind, e.message)
    })?;
    if scanned.target_expr.is_some() {
        return Err(JqError::at(
            src,
            file,
            scanned.target_offset,
            JqErrorKind::Syntax,
            alloc::format!(
                "~{}(target){{...}} is not supported in jq; use `expr | ~{}{{...}}`",
                scanned.lang,
                scanned.lang
            ),
        ));
    }
    *i = scanned.next_pos;
    Ok(Tok::Embed {
        lang: scanned.lang,
        body: scanned.body,
        mode: scanned.mode,
        raw: scanned.raw,
    })
}
