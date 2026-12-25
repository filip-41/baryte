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
    // Punctuation & delimiters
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
    // Operators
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
    // Keywords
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
    // Literals & names
    Int(i64),
    BigInt(String),
    Float(f64),
    Str(String),
    /// String interpolation delimiters: `StrStart(prefix)` -> expr -> `StrMid(piece)` -> ... -> `StrEnd(suffix)`
    StrStart(String),
    StrMid(String),
    StrEnd(String),
    Ident(String),
    /// `.field` scanned directly after `.` without intervening whitespace.
    Field(String),
    /// `.@fact` static fact step.
    FactField(String),
    /// `.@(` computed fact step opening.
    FactDynOpen,
    /// `.&attr` static attribute step.
    AttrField(String),
    /// `.&[` computed attribute step opening.
    AttrDynOpen,
    /// `$var` or `$mod::var` (without leading `$`).
    Var(String),
    /// `$__loc__`
    Loc,
    /// `@format` (without leading `@`).
    Format(String),
    /// `~lang{...}` or `~lang#{...}#` embed literal.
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
        // Skip whitespace and `#` comments (supporting `\` line continuation).
        if bytes[i].is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if bytes[i] == b'#' {
            i += 1;
            while i < bytes.len() {
                match bytes[i] {
                    b'\n' => {
                        i += 1;
                        break;
                    }
                    b'\r' if i + 1 < bytes.len() && bytes[i + 1] == b'\n' => {
                        i += 2;
                        break;
                    }
                    b'\\'
                        if i + 1 < bytes.len()
                            && (bytes[i + 1] == b'\\' || bytes[i + 1] == b'\n') =>
                    {
                        i += 2;
                    }
                    b'\\'
                        if i + 2 < bytes.len()
                            && bytes[i + 1] == b'\r'
                            && bytes[i + 2] == b'\n' =>
                    {
                        i += 3;
                    }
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
            if *paren_depth == 0 {
                modes.pop();
                i += 1;
                let (piece, continued) = lex_string_piece(src, file, &mut i, start)?;
                let kind = if continued {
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
                    Tok::StrMid(piece)
                } else {
                    Tok::StrEnd(piece)
                };
                out.push(Token {
                    kind,
                    offset: start,
                    end: i,
                });
                continue;
            }
            *paren_depth -= 1;
            i += 1;
            out.push(Token {
                kind: Tok::RParen,
                offset: start,
                end: i,
            });
            continue;
        }
        if b == b'('
            && let Some(LexMode::Interp { paren_depth }) = modes.last_mut()
        {
            *paren_depth += 1;
            i += 1;
            out.push(Token {
                kind: Tok::LParen,
                offset: start,
                end: i,
            });
            continue;
        }

        // String literal (plain or interpolated).
        if b == b'"' {
            i += 1;
            let (piece, continued) = lex_string_piece(src, file, &mut i, start)?;
            let kind = if continued {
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
                Tok::StrStart(piece)
            } else {
                Tok::Str(piece)
            };
            out.push(Token {
                kind,
                offset: start,
                end: i,
            });
            continue;
        }

        // Numbers: digits or `.digits` (not `..`).
        if b.is_ascii_digit() || (b == b'.' && next.is_ascii_digit()) {
            let kind = lex_number(src, file, &mut i)?;
            out.push(Token {
                kind,
                offset: start,
                end: i,
            });
            continue;
        }

        // Embedded query `~lang{...}` / `~lang#{...}#` / `~lang:mode{...}`.
        if b == b'~' && is_ident_start(next) {
            let tok = lex_embed(src, file, &mut i, max_depth)?;
            out.push(Token {
                kind: tok,
                offset: start,
                end: i,
            });
            continue;
        }

        // Dot forms: `..`, `.@(`, `.@fact`, `.&[`, `.&attr`, `.&"attr"`, `.field`, `.`
        if b == b'.' {
            if next == b'.' {
                i += 2;
                out.push(Token {
                    kind: Tok::DotDot,
                    offset: start,
                    end: i,
                });
                continue;
            }
            if next == b'@' {
                if after == b'(' {
                    i += 3;
                    out.push(Token {
                        kind: Tok::FactDynOpen,
                        offset: start,
                        end: i,
                    });
                    continue;
                }
                if is_ident_cont(after) {
                    let mut j = i + 2;
                    while j < bytes.len() && is_ident_cont(bytes[j]) {
                        j += 1;
                    }
                    let name = &src[i + 2..j];
                    // If followed by `"` with optional ws, treat `.` + `@format "..."` separately!
                    let mut k = j;
                    while k < bytes.len() && bytes[k].is_ascii_whitespace() {
                        k += 1;
                    }
                    if k < bytes.len() && bytes[k] == b'"' {
                        i += 1;
                        out.push(Token {
                            kind: Tok::Dot,
                            offset: start,
                            end: i,
                        });
                        continue;
                    }
                    if !super::is_known_fact(name) {
                        return Err(JqError::at(
                            src,
                            file,
                            start,
                            JqErrorKind::Syntax,
                            alloc::format!("unknown fact .@{name}"),
                        ));
                    }
                    i = j;
                    out.push(Token {
                        kind: Tok::FactField(String::from(name)),
                        offset: start,
                        end: i,
                    });
                    continue;
                }
            }
            if next == b'&' {
                if after == b'[' {
                    i += 3;
                    out.push(Token {
                        kind: Tok::AttrDynOpen,
                        offset: start,
                        end: i,
                    });
                    continue;
                }
                if after == b'"' {
                    i += 3;
                    let (name, continued) = lex_string_piece(src, file, &mut i, start)?;
                    if continued {
                        return Err(JqError::at(
                            src,
                            file,
                            start,
                            JqErrorKind::Syntax,
                            "string interpolation is not allowed in .&\"attr\" (use .&[...])",
                        ));
                    }
                    out.push(Token {
                        kind: Tok::AttrField(name),
                        offset: start,
                        end: i,
                    });
                    continue;
                }
                if is_ident_start(after) {
                    let mut j = i + 2;
                    while j < bytes.len()
                        && (is_ident_cont(bytes[j]) || bytes[j] == b':' || bytes[j] == b'-')
                    {
                        j += 1;
                    }
                    let name = String::from(&src[i + 2..j]);
                    i = j;
                    out.push(Token {
                        kind: Tok::AttrField(name),
                        offset: start,
                        end: i,
                    });
                    continue;
                }
            }
            if is_ident_start(next) {
                let mut j = i + 1;
                while j < bytes.len() && is_ident_cont(bytes[j]) {
                    j += 1;
                }
                let name = String::from(&src[i + 1..j]);
                i = j;
                out.push(Token {
                    kind: Tok::Field(name),
                    offset: start,
                    end: i,
                });
                continue;
            }
            i += 1;
            out.push(Token {
                kind: Tok::Dot,
                offset: start,
                end: i,
            });
            continue;
        }

        // Format string `@name`
        if b == b'@' && is_ident_cont(next) {
            let mut j = i + 1;
            while j < bytes.len() && is_ident_cont(bytes[j]) {
                j += 1;
            }
            let name = String::from(&src[i + 1..j]);
            i = j;
            out.push(Token {
                kind: Tok::Format(name),
                offset: start,
                end: i,
            });
            continue;
        }

        // Variable `$name` or `$mod::name`
        if b == b'$' && is_ident_start(next) {
            i += 1;
            let name = take_qualified_ident(src, &mut i);
            let kind = if name == "__loc__" {
                Tok::Loc
            } else {
                Tok::Var(name)
            };
            out.push(Token {
                kind,
                offset: start,
                end: i,
            });
            continue;
        }

        // Identifier / keyword / `mod::name`
        if is_ident_start(b) {
            let name = take_qualified_ident(src, &mut i);
            let kind = match name.as_str() {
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
            };
            out.push(Token {
                kind,
                offset: start,
                end: i,
            });
            continue;
        }

        // Multi-char and single-char operators.
        let (kind, len) = match (b, next, after) {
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
                return Err(JqError::at(
                    src,
                    file,
                    start,
                    JqErrorKind::Syntax,
                    alloc::format!(
                        "unexpected character '{}'",
                        src[start..].chars().next().unwrap_or('?')
                    ),
                ));
            }
        };
        i += len;
        out.push(Token {
            kind,
            offset: start,
            end: i,
        });
    }

    if !modes.is_empty() {
        return Err(JqError::at(
            src,
            file,
            bytes.len(),
            JqErrorKind::Syntax,
            "unterminated string interpolation",
        ));
    }

    out.push(Token {
        kind: Tok::Eof,
        offset: bytes.len(),
        end: bytes.len(),
    });
    Ok(out)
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
    while *i < bytes.len() && is_ident_cont(bytes[*i]) {
        *i += 1;
    }
    while *i + 2 < bytes.len()
        && bytes[*i] == b':'
        && bytes[*i + 1] == b':'
        && is_ident_start(bytes[*i + 2])
    {
        *i += 2;
        while *i < bytes.len() && is_ident_cont(bytes[*i]) {
            *i += 1;
        }
    }
    String::from(&src[start..*i])
}

fn lex_number(src: &str, file: &str, i: &mut usize) -> Result<Tok, JqError> {
    let bytes = src.as_bytes();
    let start = *i;
    let mut is_float = false;
    while *i < bytes.len() && bytes[*i].is_ascii_digit() {
        *i += 1;
    }
    if *i < bytes.len() && bytes[*i] == b'.' {
        // Only consume `.` if followed by digit (or was leading `.5`, or valid jq `1.`? No, jq allows `1.5` and `.5`, NOT `1.foo`!).
        if bytes.get(*i + 1).is_some_and(u8::is_ascii_digit) {
            is_float = true;
            *i += 1;
            while *i < bytes.len() && bytes[*i].is_ascii_digit() {
                *i += 1;
            }
        }
    }
    if *i < bytes.len() && (bytes[*i] == b'e' || bytes[*i] == b'E') {
        let mut j = *i + 1;
        if j < bytes.len() && (bytes[j] == b'+' || bytes[j] == b'-') {
            j += 1;
        }
        if j < bytes.len() && bytes[j].is_ascii_digit() {
            is_float = true;
            *i = j;
            while *i < bytes.len() && bytes[*i].is_ascii_digit() {
                *i += 1;
            }
        }
    }
    let text = &src[start..*i];
    if !is_float {
        if let Ok(v) = text.parse::<i64>() {
            return Ok(Tok::Int(v));
        }
        return Ok(Tok::BigInt(String::from(text)));
    }
    let f = text.parse::<f64>().map_err(|_| {
        JqError::at(
            src,
            file,
            start,
            JqErrorKind::Syntax,
            "invalid numeric literal",
        )
    })?;
    Ok(Tok::Float(f))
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
            return Err(JqError::at(
                src,
                file,
                *i,
                JqErrorKind::Syntax,
                "Invalid string: control characters from U+0000 through U+001F must be escaped",
            ));
        }
        if b == b'\\' {
            let esc_off = *i;
            *i += 1;
            if *i >= bytes.len() {
                return Err(JqError::at(
                    src,
                    file,
                    esc_off,
                    JqErrorKind::Syntax,
                    "unterminated string escape",
                ));
            }
            match bytes[*i] {
                b'(' => {
                    *i += 1;
                    return Ok((out, true));
                }
                b'"' => {
                    out.push('"');
                    *i += 1;
                }
                b'\\' => {
                    out.push('\\');
                    *i += 1;
                }
                b'/' => {
                    out.push('/');
                    *i += 1;
                }
                b'b' => {
                    out.push('\x08');
                    *i += 1;
                }
                b'f' => {
                    out.push('\x0C');
                    *i += 1;
                }
                b'n' => {
                    out.push('\n');
                    *i += 1;
                }
                b'r' => {
                    out.push('\r');
                    *i += 1;
                }
                b't' => {
                    out.push('\t');
                    *i += 1;
                }
                b'u' => {
                    *i += 1;
                    let u1 = read_hex4(src, file, i, esc_off)?;
                    if (0xD800..=0xDBFF).contains(&u1) {
                        if *i + 2 <= bytes.len() && bytes[*i] == b'\\' && bytes[*i + 1] == b'u' {
                            *i += 2;
                            let u2 = read_hex4(src, file, i, esc_off)?;
                            if !(0xDC00..=0xDFFF).contains(&u2) {
                                return Err(JqError::at(
                                    src,
                                    file,
                                    esc_off,
                                    JqErrorKind::Syntax,
                                    "Invalid \\uXXXX\\uXXXX surrogate pair escape",
                                ));
                            }
                            let cp = 0x10000
                                + (((u32::from(u1) - 0xD800) << 10) | (u32::from(u2) - 0xDC00));
                            out.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
                        } else {
                            return Err(JqError::at(
                                src,
                                file,
                                esc_off,
                                JqErrorKind::Syntax,
                                "Invalid \\uXXXX\\uXXXX surrogate pair escape",
                            ));
                        }
                    } else if (0xDC00..=0xDFFF).contains(&u1) {
                        // Match jq 1.8.2 string literal behavior (`ported.test:6`): lone low surrogate -> U+FFFD.
                        out.push('\u{FFFD}');
                    } else {
                        out.push(char::from_u32(u32::from(u1)).unwrap_or('\u{FFFD}'));
                    }
                }
                other => {
                    return Err(JqError::at(
                        src,
                        file,
                        esc_off,
                        JqErrorKind::Syntax,
                        alloc::format!("Invalid escape '\\{}'", other as char),
                    ));
                }
            }
            continue;
        }
        let ch = src[*i..].chars().next().ok_or_else(|| {
            JqError::at(
                src,
                file,
                *i,
                JqErrorKind::Syntax,
                "invalid UTF-8 in string",
            )
        })?;
        out.push(ch);
        *i += ch.len_utf8();
    }
    Err(JqError::at(
        src,
        file,
        str_start,
        JqErrorKind::Syntax,
        "unterminated string literal",
    ))
}

fn read_hex4(src: &str, file: &str, i: &mut usize, err_off: usize) -> Result<u16, JqError> {
    let bytes = src.as_bytes();
    if *i + 4 > bytes.len() {
        return Err(JqError::at(
            src,
            file,
            err_off,
            JqErrorKind::Syntax,
            "Invalid \\uXXXX escape",
        ));
    }
    let mut val = 0u16;
    for k in 0..4 {
        let Some(n) = hex_nib(bytes[*i + k]) else {
            return Err(JqError::at(
                src,
                file,
                err_off,
                JqErrorKind::Syntax,
                "Invalid \\uXXXX escape",
            ));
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
    *i = scanned.next_pos;
    Ok(Tok::Embed {
        lang: scanned.lang,
        body: scanned.body,
        mode: scanned.mode,
        raw: scanned.raw,
    })
}
