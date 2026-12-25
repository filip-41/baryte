//! Excel/ODS formula parser, dependency DAG builder, cycle detector, and topological recalculator.
//!
//! Pure `no_std + alloc`, `#![forbid(unsafe_code)]`, supporting A1 / `$A$1` references, ranges
//! (`A1:B10`), cross-sheet references (`Sheet2!A1`, `'My Sheet'!A1`), ODS OpenFormula bracketed
//! references (`[.A1:.B5]`), Excel operators and precedence, core spreadsheet functions, cycle
//! detection (`#CYCLE!`), and topological dirty-cell recalculation.

#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::collections::{BTreeMap, BTreeSet, VecDeque};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use super::dates::{
    date32_to_excel_serial, f64_ceil, f64_floor, f64_round, f64_trunc, format_date32_iso,
    format_timestamp_us_iso, timestamp_us_to_excel_serial,
};
use super::{
    CellCoord, CellData, CellValue, SheetError, SheetLimits, WorkbookData, col_to_letters,
    letters_to_col,
};

/// Single cell reference inside a parsed formula AST.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CellRef {
    /// Optional target sheet name (`None` = current sheet).
    pub sheet: Option<String>,
    /// Zero-based row index.
    pub row: u32,
    /// Zero-based column index.
    pub col: u32,
    /// Whether column was anchored with `$`.
    pub abs_col: bool,
    /// Whether row was anchored with `$`.
    pub abs_row: bool,
}

/// Binary operators in Excel formula precedence order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOp {
    /// Addition (`+`).
    Add,
    /// Subtraction (`-`).
    Sub,
    /// Multiplication (`*`).
    Mul,
    /// Division (`/`).
    Div,
    /// Exponentiation (`^`).
    Pow,
    /// Text concatenation (`&`).
    Concat,
    /// Equality (`=`).
    Eq,
    /// Inequality (`<>`).
    Ne,
    /// Less than (`<`).
    Lt,
    /// Less than or equal (`<=`).
    Le,
    /// Greater than (`>`).
    Gt,
    /// Greater than or equal (`>=`).
    Ge,
}

/// Unary operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    /// Unary plus (`+x`).
    Pos,
    /// Unary negation (`-x`).
    Neg,
    /// Postfix percent (`x%` => `x / 100`).
    Percent,
}

/// Parsed spreadsheet formula expression AST.
#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    /// Numeric literal.
    Number(f64),
    /// String literal.
    Str(String),
    /// Boolean literal.
    Bool(bool),
    /// Error literal (e.g. `#DIV/0!`, `#REF!`, `#CYCLE!`).
    Error(String),
    /// Single cell reference (`A1`, `$A$1`, `Sheet2!B3`).
    Cell(CellRef),
    /// Rectangular range reference (`A1:B10`, `Sheet2!A1:B10`).
    Range {
        /// Optional sheet qualifier.
        sheet: Option<String>,
        /// Top-left / start cell.
        start: CellRef,
        /// Bottom-right / end cell.
        end: CellRef,
    },
    /// Unary operation.
    Unary {
        /// Operator kind.
        op: UnaryOp,
        /// Operand expression.
        expr: Box<Expr>,
    },
    /// Binary operation.
    Binary {
        /// Operator kind.
        op: BinaryOp,
        /// Left operand.
        lhs: Box<Expr>,
        /// Right operand.
        rhs: Box<Expr>,
    },
    /// Function call (`SUM(...)`, `IF(...)`, etc.).
    Call {
        /// Uppercased function name.
        name: String,
        /// Argument expressions.
        args: Vec<Expr>,
    },
}

/// Summary returned by [`recalculate_workbook`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RecalcReport {
    /// Cells whose cached values were evaluated/updated (sheet index + coordinate).
    pub updated: Vec<(usize, CellCoord)>,
    /// Cells detected as part of a circular dependency cycle (`#CYCLE!`).
    pub cycles: Vec<(usize, CellCoord)>,
}

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Number(f64),
    Str(String),
    Bool(bool),
    Error(String),
    Ident(String),
    QuotedSheet(String),
    LParen,
    RParen,
    Comma,
    Colon,
    Bang,
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    Amp,
    Percent,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Eof,
}

/// Normalizes an ODS OpenFormula (`of:=...` / `oooc:=...` with `[.A1:.B5]` / `[$Sheet2.A1]`) or
/// Excel formula string into canonical Excel formula syntax (without leading `=`).
#[must_use]
pub fn normalize_formula(raw: &str) -> String {
    let mut s = raw.trim();
    if let Some(rest) = s.strip_prefix("of:").or_else(|| s.strip_prefix("oooc:")) {
        s = rest.trim_start();
    }
    if let Some(rest) = s.strip_prefix('=') {
        s = rest.trim_start();
    }
    if !s.contains('[') {
        return s.to_string();
    }
    // Translate ODS bracketed references: `[.A1]` -> `A1`, `[.A1:.B2]` -> `A1:B2`,
    // `[$Sheet2.A1]` -> `Sheet2!A1`, `['My Sheet'.A1:.'B2']` -> `'My Sheet'!A1:B2`, `;` -> `,`.
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    let mut in_str = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            out.push(b as char);
            if b == b'"' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'"' {
                    out.push('"');
                    i += 2;
                    continue;
                }
                in_str = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'"' => {
                in_str = true;
                out.push('"');
                i += 1;
            }
            b';' => {
                out.push(',');
                i += 1;
            }
            b'[' => {
                if let Some(rel) = s[i + 1..].find(']') {
                    let inner = &s[i + 1..i + 1 + rel];
                    translate_ods_ref(inner, &mut out);
                    i += rel + 2;
                } else {
                    out.push('[');
                    i += 1;
                }
            }
            _ => {
                let ch = s[i..].chars().next().unwrap();
                out.push(ch);
                i += ch.len_utf8();
            }
        }
    }
    out
}

fn translate_ods_ref(inner: &str, out: &mut String) {
    if let Some((left, right)) = inner.split_once(':') {
        translate_ods_single_ref(left, out, true);
        out.push(':');
        translate_ods_single_ref(right, out, false);
    } else {
        translate_ods_single_ref(inner, out, true);
    }
}

fn translate_ods_single_ref(part: &str, out: &mut String, emit_sheet: bool) {
    let p = part.trim();
    if let Some(rest) = p.strip_prefix('.') {
        out.push_str(rest);
        return;
    }
    if let Some(dot) = find_ods_sheet_dot(p) {
        let sheet = p[..dot].trim().trim_start_matches('$');
        let cell = &p[dot + 1..];
        if emit_sheet && !sheet.is_empty() {
            out.push_str(sheet);
            out.push('!');
        }
        out.push_str(cell);
    } else {
        out.push_str(p);
    }
}

fn find_ods_sheet_dot(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    let mut in_q = false;
    let mut i = 0usize;
    while i < b.len() {
        if in_q {
            if b[i] == b'\'' {
                if i + 1 < b.len() && b[i + 1] == b'\'' {
                    i += 2;
                    continue;
                }
                in_q = false;
            }
        } else if b[i] == b'\'' {
            in_q = true;
        } else if b[i] == b'.' {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn lex_formula(src: &str) -> Result<Vec<Token>, SheetError> {
    let bytes = src.as_bytes();
    let mut tokens = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        match b {
            b'(' => {
                tokens.push(Token::LParen);
                i += 1;
            }
            b')' => {
                tokens.push(Token::RParen);
                i += 1;
            }
            b',' => {
                tokens.push(Token::Comma);
                i += 1;
            }
            b':' => {
                tokens.push(Token::Colon);
                i += 1;
            }
            b'!' => {
                tokens.push(Token::Bang);
                i += 1;
            }
            b'+' => {
                tokens.push(Token::Plus);
                i += 1;
            }
            b'-' => {
                tokens.push(Token::Minus);
                i += 1;
            }
            b'*' => {
                tokens.push(Token::Star);
                i += 1;
            }
            b'/' => {
                tokens.push(Token::Slash);
                i += 1;
            }
            b'^' => {
                tokens.push(Token::Caret);
                i += 1;
            }
            b'&' => {
                tokens.push(Token::Amp);
                i += 1;
            }
            b'%' => {
                tokens.push(Token::Percent);
                i += 1;
            }
            b'=' => {
                tokens.push(Token::Eq);
                i += 1;
            }
            b'<' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'>' {
                    tokens.push(Token::Ne);
                    i += 2;
                } else if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    tokens.push(Token::Le);
                    i += 2;
                } else {
                    tokens.push(Token::Lt);
                    i += 1;
                }
            }
            b'>' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    tokens.push(Token::Ge);
                    i += 2;
                } else {
                    tokens.push(Token::Gt);
                    i += 1;
                }
            }
            b'"' => {
                i += 1;
                let mut s = String::new();
                let mut closed = false;
                while i < bytes.len() {
                    if bytes[i] == b'"' {
                        if i + 1 < bytes.len() && bytes[i + 1] == b'"' {
                            s.push('"');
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
                    return Err(SheetError::Formula(
                        "unterminated string literal in formula",
                    ));
                }
                tokens.push(Token::Str(s));
            }
            b'\'' => {
                i += 1;
                let mut s = String::new();
                let mut closed = false;
                while i < bytes.len() {
                    if bytes[i] == b'\'' {
                        if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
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
                    return Err(SheetError::Formula(
                        "unterminated quoted sheet name in formula",
                    ));
                }
                tokens.push(Token::QuotedSheet(s));
            }
            b'#' => {
                let start = i;
                i += 1;
                while i < bytes.len()
                    && (bytes[i].is_ascii_alphanumeric()
                        || matches!(bytes[i], b'/' | b'!' | b'?' | b'_'))
                {
                    let ch = bytes[i];
                    i += 1;
                    if ch == b'!' || ch == b'?' {
                        break;
                    }
                }
                tokens.push(Token::Error(src[start..i].to_ascii_uppercase()));
            }
            b'0'..=b'9' | b'.' => {
                let start = i;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                if i < bytes.len() && bytes[i] == b'.' {
                    i += 1;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
                    let save = i;
                    i += 1;
                    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
                        i += 1;
                    }
                    let dstart = i;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    if i == dstart {
                        i = save;
                    }
                }
                let num: f64 = src[start..i]
                    .parse()
                    .map_err(|_| SheetError::Formula("invalid numeric literal in formula"))?;
                tokens.push(Token::Number(num));
            }
            _ if b.is_ascii_alphabetic() || b == b'$' || b == b'_' => {
                let start = i;
                while i < bytes.len()
                    && (bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'$' | b'_' | b'.'))
                {
                    i += 1;
                }
                let ident = &src[start..i];
                if ident.eq_ignore_ascii_case("TRUE") {
                    tokens.push(Token::Bool(true));
                } else if ident.eq_ignore_ascii_case("FALSE") {
                    tokens.push(Token::Bool(false));
                } else {
                    tokens.push(Token::Ident(ident.to_string()));
                }
            }
            _ => {
                return Err(SheetError::Formula("unexpected character in formula"));
            }
        }
    }
    tokens.push(Token::Eof);
    Ok(tokens)
}

/// Parses a single A1 reference token (`A1`, `$A$1`, `$A1`, `A$1`) into a [`CellRef`].
pub(crate) fn parse_cell_ref_token(s: &str, sheet: Option<String>) -> Option<CellRef> {
    let b = s.as_bytes();
    if b.is_empty() {
        return None;
    }
    let mut i = 0usize;
    let abs_col = if b[i] == b'$' {
        i += 1;
        true
    } else {
        false
    };
    let col_start = i;
    while i < b.len() && b[i].is_ascii_alphabetic() {
        i += 1;
    }
    if i == col_start || i - col_start > 3 {
        return None;
    }
    let col = letters_to_col(&s[col_start..i])?;
    let abs_row = if i < b.len() && b[i] == b'$' {
        i += 1;
        true
    } else {
        false
    };
    let row_start = i;
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
    }
    if i == row_start || i != b.len() {
        return None;
    }
    let row_1: u32 = s[row_start..].parse().ok()?;
    if row_1 == 0 {
        return None;
    }
    Some(CellRef {
        sheet,
        row: row_1 - 1,
        col,
        abs_col,
        abs_row,
    })
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    depth: usize,
    max_depth: usize,
}

impl Parser {
    fn peek(&self) -> &Token {
        self.tokens.get(self.pos).unwrap_or(&Token::Eof)
    }

    fn next_tok(&mut self) -> Token {
        let t = self.peek().clone();
        if self.pos < self.tokens.len() {
            self.pos += 1;
        }
        t
    }

    fn parse_expr(&mut self) -> Result<Expr, SheetError> {
        self.depth += 1;
        if self.depth > self.max_depth {
            return Err(SheetError::LimitExceeded(
                "formula expression nesting depth exceeded",
            ));
        }
        let res = self.parse_cmp();
        self.depth -= 1;
        res
    }

    fn parse_cmp(&mut self) -> Result<Expr, SheetError> {
        let mut lhs = self.parse_concat()?;
        loop {
            let op = match self.peek() {
                Token::Eq => BinaryOp::Eq,
                Token::Ne => BinaryOp::Ne,
                Token::Lt => BinaryOp::Lt,
                Token::Le => BinaryOp::Le,
                Token::Gt => BinaryOp::Gt,
                Token::Ge => BinaryOp::Ge,
                _ => break,
            };
            self.next_tok();
            let rhs = self.parse_concat()?;
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_concat(&mut self) -> Result<Expr, SheetError> {
        let mut lhs = self.parse_add()?;
        while matches!(self.peek(), Token::Amp) {
            self.next_tok();
            let rhs = self.parse_add()?;
            lhs = Expr::Binary {
                op: BinaryOp::Concat,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<Expr, SheetError> {
        let mut lhs = self.parse_mul()?;
        loop {
            let op = match self.peek() {
                Token::Plus => BinaryOp::Add,
                Token::Minus => BinaryOp::Sub,
                _ => break,
            };
            self.next_tok();
            let rhs = self.parse_mul()?;
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<Expr, SheetError> {
        let mut lhs = self.parse_pow()?;
        loop {
            let op = match self.peek() {
                Token::Star => BinaryOp::Mul,
                Token::Slash => BinaryOp::Div,
                _ => break,
            };
            self.next_tok();
            let rhs = self.parse_pow()?;
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_pow(&mut self) -> Result<Expr, SheetError> {
        let lhs = self.parse_unary()?;
        if matches!(self.peek(), Token::Caret) {
            self.next_tok();
            let rhs = self.parse_pow()?; // right-associative
            return Ok(Expr::Binary {
                op: BinaryOp::Pow,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            });
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Expr, SheetError> {
        match self.peek() {
            Token::Plus => {
                self.next_tok();
                let inner = self.parse_unary()?;
                Ok(Expr::Unary {
                    op: UnaryOp::Pos,
                    expr: Box::new(inner),
                })
            }
            Token::Minus => {
                self.next_tok();
                let inner = self.parse_unary()?;
                Ok(Expr::Unary {
                    op: UnaryOp::Neg,
                    expr: Box::new(inner),
                })
            }
            _ => self.parse_postfix(),
        }
    }

    fn parse_postfix(&mut self) -> Result<Expr, SheetError> {
        let mut expr = self.parse_primary()?;
        while matches!(self.peek(), Token::Percent) {
            self.next_tok();
            expr = Expr::Unary {
                op: UnaryOp::Percent,
                expr: Box::new(expr),
            };
        }
        Ok(expr)
    }

    fn parse_primary(&mut self) -> Result<Expr, SheetError> {
        match self.peek().clone() {
            Token::Number(n) => {
                self.next_tok();
                Ok(Expr::Number(n))
            }
            Token::Str(s) => {
                self.next_tok();
                Ok(Expr::Str(s))
            }
            Token::Bool(b) => {
                self.next_tok();
                Ok(Expr::Bool(b))
            }
            Token::Error(e) => {
                self.next_tok();
                Ok(Expr::Error(e))
            }
            Token::LParen => {
                self.next_tok();
                let inner = self.parse_expr()?;
                if !matches!(self.next_tok(), Token::RParen) {
                    return Err(SheetError::Formula("expected ')' in formula"));
                }
                Ok(inner)
            }
            Token::QuotedSheet(sheet) => {
                self.next_tok();
                if !matches!(self.next_tok(), Token::Bang) {
                    return Err(SheetError::Formula(
                        "expected '!' after quoted sheet name in formula",
                    ));
                }
                self.parse_ref_after_sheet(Some(sheet))
            }
            Token::Ident(ident) => {
                self.next_tok();
                if matches!(self.peek(), Token::Bang) {
                    self.next_tok();
                    return self.parse_ref_after_sheet(Some(ident));
                }
                if matches!(self.peek(), Token::LParen) {
                    self.next_tok();
                    let mut args = Vec::new();
                    if !matches!(self.peek(), Token::RParen) {
                        loop {
                            args.push(self.parse_expr()?);
                            if matches!(self.peek(), Token::Comma) {
                                self.next_tok();
                            } else {
                                break;
                            }
                        }
                    }
                    if !matches!(self.next_tok(), Token::RParen) {
                        return Err(SheetError::Formula("expected ')' after function arguments"));
                    }
                    return Ok(Expr::Call {
                        name: ident.to_ascii_uppercase(),
                        args,
                    });
                }
                if let Some(cref) = parse_cell_ref_token(&ident, None) {
                    return self.maybe_range(cref);
                }
                // Unknown bare identifier => Excel `#NAME?` error literal
                Ok(Expr::Error(String::from("#NAME?")))
            }
            _ => Err(SheetError::Formula("unexpected token in formula")),
        }
    }

    fn parse_ref_after_sheet(&mut self, sheet: Option<String>) -> Result<Expr, SheetError> {
        let tok = self.next_tok();
        let ident = match tok {
            Token::Ident(s) => s,
            Token::Error(e) => return Ok(Expr::Error(e)),
            _ => {
                return Err(SheetError::Formula(
                    "expected cell reference after sheet qualifier '!'",
                ));
            }
        };
        let Some(start) = parse_cell_ref_token(&ident, sheet) else {
            return Ok(Expr::Error(String::from("#REF!")));
        };
        self.maybe_range(start)
    }

    fn maybe_range(&mut self, start: CellRef) -> Result<Expr, SheetError> {
        if matches!(self.peek(), Token::Colon) {
            self.next_tok();
            let end_ident = match self.next_tok() {
                Token::Ident(s) => s,
                Token::QuotedSheet(sh) if matches!(self.peek(), Token::Bang) => {
                    self.next_tok();
                    let _ = sh;
                    match self.next_tok() {
                        Token::Ident(s) => s,
                        _ => return Ok(Expr::Error(String::from("#REF!"))),
                    }
                }
                _ => return Err(SheetError::Formula("expected cell reference after ':'")),
            };
            // Optional repeated `Sheet!` before range end.
            let final_ident = if matches!(self.peek(), Token::Bang) {
                self.next_tok();
                match self.next_tok() {
                    Token::Ident(s) => s,
                    _ => return Ok(Expr::Error(String::from("#REF!"))),
                }
            } else {
                end_ident
            };
            let Some(end) = parse_cell_ref_token(&final_ident, start.sheet.clone()) else {
                return Ok(Expr::Error(String::from("#REF!")));
            };
            let sheet = start.sheet.clone();
            Ok(Expr::Range { sheet, start, end })
        } else {
            Ok(Expr::Cell(start))
        }
    }
}

/// Parses an Excel or ODS formula string into an [`Expr`] AST.
pub fn parse_formula(raw: &str, max_depth: usize) -> Result<Expr, SheetError> {
    let norm = normalize_formula(raw);
    let tokens = lex_formula(&norm)?;
    let mut parser = Parser {
        tokens,
        pos: 0,
        depth: 0,
        max_depth: max_depth.max(4),
    };
    let expr = parser.parse_expr()?;
    if !matches!(parser.peek(), Token::Eof) {
        return Err(SheetError::Formula("trailing tokens in formula"));
    }
    Ok(expr)
}

/// Shifts relative cell references inside an Excel formula by `(drow, dcol)` (used to materialize
/// XLSX shared formulas `<f t="shared" si="...">`).
#[must_use]
pub(crate) fn shift_formula_refs(formula: &str, drow: i64, dcol: i64) -> String {
    if drow == 0 && dcol == 0 {
        return formula.to_string();
    }
    let bytes = formula.as_bytes();
    let mut out = String::with_capacity(formula.len() + 8);
    let mut i = 0usize;
    let mut in_str = false;
    let mut in_quote = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            out.push(b as char);
            if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if in_quote {
            out.push(b as char);
            if b == b'\'' {
                in_quote = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_str = true;
            out.push('"');
            i += 1;
            continue;
        }
        if b == b'\'' {
            in_quote = true;
            out.push('\'');
            i += 1;
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'$' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'$') {
                i += 1;
            }
            let tok = &formula[start..i];
            let next_is_paren_or_bang = i < bytes.len() && (bytes[i] == b'(' || bytes[i] == b'!');
            if !next_is_paren_or_bang && let Some(cref) = parse_cell_ref_token(tok, None) {
                let nc = if cref.abs_col {
                    i64::from(cref.col)
                } else {
                    i64::from(cref.col) + dcol
                };
                let nr = if cref.abs_row {
                    i64::from(cref.row)
                } else {
                    i64::from(cref.row) + drow
                };
                if nc < 0 || nr < 0 {
                    out.push_str("#REF!");
                } else {
                    if cref.abs_col {
                        out.push('$');
                    }
                    out.push_str(&col_to_letters(nc as u32));
                    if cref.abs_row {
                        out.push('$');
                    }
                    out.push_str(&(nr + 1).to_string());
                }
                continue;
            }
            out.push_str(tok);
            continue;
        }
        let ch = formula[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Evaluates a parsed formula [`Expr`] against `wb` in the context of sheet `sheet_idx`.
#[must_use]
pub fn eval_expr(expr: &Expr, wb: &WorkbookData, sheet_idx: usize) -> CellValue {
    match expr {
        Expr::Number(n) => num_to_cell(*n),
        Expr::Str(s) => CellValue::Str(s.clone()),
        Expr::Bool(b) => CellValue::Bool(*b),
        Expr::Error(e) => CellValue::Error(e.clone()),
        Expr::Cell(cref) => resolve_cell(cref, wb, sheet_idx),
        Expr::Range { .. } => CellValue::Error(String::from("#VALUE!")),
        Expr::Unary { op, expr } => {
            let v = eval_expr(expr, wb, sheet_idx);
            if let CellValue::Error(_) = v {
                return v;
            }
            let Some(n) = to_number(&v, wb.date_1904) else {
                return CellValue::Error(String::from("#VALUE!"));
            };
            match op {
                UnaryOp::Pos => num_to_cell(n),
                UnaryOp::Neg => num_to_cell(-n),
                UnaryOp::Percent => num_to_cell(n / 100.0),
            }
        }
        Expr::Binary { op, lhs, rhs } => {
            let lv = eval_expr(lhs, wb, sheet_idx);
            if let CellValue::Error(_) = lv {
                return lv;
            }
            let rv = eval_expr(rhs, wb, sheet_idx);
            if let CellValue::Error(_) = rv {
                return rv;
            }
            eval_binary(*op, &lv, &rv, wb.date_1904)
        }
        Expr::Call { name, args } => eval_function(name, args, wb, sheet_idx),
    }
}

fn find_sheet_index(wb: &WorkbookData, name: Option<&str>, cur: usize) -> Option<usize> {
    match name {
        None => (cur < wb.sheets.len()).then_some(cur),
        Some(n) => wb
            .sheets
            .iter()
            .position(|s| s.name.eq_ignore_ascii_case(n)),
    }
}

fn resolve_cell(cref: &CellRef, wb: &WorkbookData, cur_sheet: usize) -> CellValue {
    let Some(si) = find_sheet_index(wb, cref.sheet.as_deref(), cur_sheet) else {
        return CellValue::Error(String::from("#REF!"));
    };
    wb.sheets[si]
        .cells
        .get(&CellCoord {
            row: cref.row,
            col: cref.col,
        })
        .map_or(CellValue::Empty, |c| c.value.clone())
}

fn num_to_cell(n: f64) -> CellValue {
    if !n.is_finite() {
        return CellValue::Error(String::from("#NUM!"));
    }
    let clean = if n == 0.0 { 0.0 } else { n };
    if f64_trunc(clean) == clean && clean >= (i64::MIN as f64) && clean < (i64::MAX as f64) {
        let i = clean as i64;
        if (i as f64) == clean {
            return CellValue::Int(i);
        }
    }
    CellValue::Float(clean)
}

fn to_number(v: &CellValue, date_1904: bool) -> Option<f64> {
    match v {
        CellValue::Empty => Some(0.0),
        CellValue::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        CellValue::Int(i) => Some(*i as f64),
        CellValue::Float(f) => Some(*f),
        CellValue::Date(d) => Some(date32_to_excel_serial(*d, date_1904)),
        CellValue::Timestamp(us) => Some(timestamp_us_to_excel_serial(*us, date_1904)),
        CellValue::Str(s) => s.trim().parse::<f64>().ok(),
        CellValue::Error(_) => None,
    }
}

fn to_number_strict_in_range(v: &CellValue, date_1904: bool) -> Option<f64> {
    match v {
        CellValue::Int(i) => Some(*i as f64),
        CellValue::Float(f) => Some(*f),
        CellValue::Date(d) => Some(date32_to_excel_serial(*d, date_1904)),
        CellValue::Timestamp(us) => Some(timestamp_us_to_excel_serial(*us, date_1904)),
        _ => None,
    }
}

fn to_bool(v: &CellValue, date_1904: bool) -> Option<bool> {
    match v {
        CellValue::Empty => Some(false),
        CellValue::Bool(b) => Some(*b),
        CellValue::Int(i) => Some(*i != 0),
        CellValue::Float(f) => Some(*f != 0.0),
        CellValue::Date(d) => Some(date32_to_excel_serial(*d, date_1904) != 0.0),
        CellValue::Timestamp(us) => Some(timestamp_us_to_excel_serial(*us, date_1904) != 0.0),
        CellValue::Str(s) => {
            if s.eq_ignore_ascii_case("TRUE") {
                Some(true)
            } else if s.eq_ignore_ascii_case("FALSE") {
                Some(false)
            } else {
                None
            }
        }
        CellValue::Error(_) => None,
    }
}

fn to_text(v: &CellValue) -> String {
    match v {
        CellValue::Empty => String::new(),
        CellValue::Bool(true) => String::from("TRUE"),
        CellValue::Bool(false) => String::from("FALSE"),
        CellValue::Int(i) => format!("{i}"),
        CellValue::Float(f) => format!("{f}"),
        CellValue::Str(s) => s.clone(),
        CellValue::Date(d) => format_date32_iso(*d),
        CellValue::Timestamp(us) => format_timestamp_us_iso(*us),
        CellValue::Error(e) => e.clone(),
    }
}

fn eval_binary(op: BinaryOp, lv: &CellValue, rv: &CellValue, date_1904: bool) -> CellValue {
    match op {
        BinaryOp::Concat => {
            let mut s = to_text(lv);
            s.push_str(&to_text(rv));
            CellValue::Str(s)
        }
        BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div | BinaryOp::Pow => {
            let (Some(a), Some(b)) = (to_number(lv, date_1904), to_number(rv, date_1904)) else {
                return CellValue::Error(String::from("#VALUE!"));
            };
            match op {
                BinaryOp::Add => num_to_cell(a + b),
                BinaryOp::Sub => num_to_cell(a - b),
                BinaryOp::Mul => num_to_cell(a * b),
                BinaryOp::Div => {
                    if b == 0.0 {
                        CellValue::Error(String::from("#DIV/0!"))
                    } else {
                        num_to_cell(a / b)
                    }
                }
                BinaryOp::Pow => match f64_pow(a, b) {
                    Some(r) => num_to_cell(r),
                    None => CellValue::Error(String::from("#NUM!")),
                },
                _ => unreachable!(),
            }
        }
        BinaryOp::Eq | BinaryOp::Ne | BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge => {
            let ord = compare_cell_values(lv, rv, date_1904);
            let res = match op {
                BinaryOp::Eq => ord == core::cmp::Ordering::Equal,
                BinaryOp::Ne => ord != core::cmp::Ordering::Equal,
                BinaryOp::Lt => ord == core::cmp::Ordering::Less,
                BinaryOp::Le => ord != core::cmp::Ordering::Greater,
                BinaryOp::Gt => ord == core::cmp::Ordering::Greater,
                BinaryOp::Ge => ord != core::cmp::Ordering::Less,
                _ => unreachable!(),
            };
            CellValue::Bool(res)
        }
    }
}

fn compare_cell_values(a: &CellValue, b: &CellValue, date_1904: bool) -> core::cmp::Ordering {
    use core::cmp::Ordering;
    // Empty coerces to 0 against numbers, "" against strings, false against bools.
    match (a, b) {
        (CellValue::Empty, CellValue::Empty) => Ordering::Equal,
        (CellValue::Empty, CellValue::Str(s)) => "".cmp(s.as_str()),
        (CellValue::Str(s), CellValue::Empty) => s.as_str().cmp(""),
        (CellValue::Empty, CellValue::Bool(bv)) => false.cmp(bv),
        (CellValue::Bool(av), CellValue::Empty) => av.cmp(&false),
        (CellValue::Str(sa), CellValue::Str(sb)) => cmp_ascii_case_insensitive(sa, sb),
        (CellValue::Bool(ba), CellValue::Bool(bb)) => ba.cmp(bb),
        _ => {
            if let (Some(na), Some(nb)) = (
                to_number_strict_or_empty(a, date_1904),
                to_number_strict_or_empty(b, date_1904),
            ) {
                return na.partial_cmp(&nb).unwrap_or(Ordering::Equal);
            }
            // Excel cross-type ordering: Number < Text < Bool
            type_rank(a).cmp(&type_rank(b))
        }
    }
}

fn to_number_strict_or_empty(v: &CellValue, date_1904: bool) -> Option<f64> {
    match v {
        CellValue::Empty => Some(0.0),
        other => to_number_strict_in_range(other, date_1904),
    }
}

const fn type_rank(v: &CellValue) -> u8 {
    match v {
        CellValue::Empty
        | CellValue::Int(_)
        | CellValue::Float(_)
        | CellValue::Date(_)
        | CellValue::Timestamp(_) => 0,
        CellValue::Str(_) => 1,
        CellValue::Bool(_) => 2,
        CellValue::Error(_) => 3,
    }
}

fn cmp_ascii_case_insensitive(a: &str, b: &str) -> core::cmp::Ordering {
    for (ca, cb) in a.chars().zip(b.chars()) {
        let la = ca.to_ascii_lowercase();
        let lb = cb.to_ascii_lowercase();
        match la.cmp(&lb) {
            core::cmp::Ordering::Equal => {}
            ord => return ord,
        }
    }
    a.len().cmp(&b.len())
}

fn expand_range_coords(
    start: &CellRef,
    end: &CellRef,
    max_cells: usize,
) -> Result<(u32, u32, u32, u32), SheetError> {
    let r0 = start.row.min(end.row);
    let r1 = start.row.max(end.row);
    let c0 = start.col.min(end.col);
    let c1 = start.col.max(end.col);
    let cells = u64::from(r1 - r0 + 1).saturating_mul(u64::from(c1 - c0 + 1));
    if cells > max_cells as u64 {
        return Err(SheetError::LimitExceeded(
            "formula range exceeds maximum allowed cell span",
        ));
    }
    Ok((r0, r1, c0, c1))
}

fn collect_arg_values(
    args: &[Expr],
    wb: &WorkbookData,
    sheet_idx: usize,
) -> Result<Vec<(CellValue, bool)>, CellValue> {
    let mut vals = Vec::new();
    for arg in args {
        match arg {
            Expr::Range { sheet, start, end } => {
                let Some(si) = find_sheet_index(wb, sheet.as_deref(), sheet_idx) else {
                    return Err(CellValue::Error(String::from("#REF!")));
                };
                let Ok((r0, r1, c0, c1)) = expand_range_coords(start, end, 1_048_576) else {
                    return Err(CellValue::Error(String::from("#NUM!")));
                };
                let sh = &wb.sheets[si];
                for r in r0..=r1 {
                    for c in c0..=c1 {
                        let cv = sh
                            .cells
                            .get(&CellCoord { row: r, col: c })
                            .map_or(CellValue::Empty, |cd| cd.value.clone());
                        if let CellValue::Error(_) = cv {
                            return Err(cv);
                        }
                        vals.push((cv, true));
                    }
                }
            }
            _ => {
                let cv = eval_expr(arg, wb, sheet_idx);
                if let CellValue::Error(_) = cv {
                    return Err(cv);
                }
                vals.push((cv, false));
            }
        }
    }
    Ok(vals)
}

fn eval_range_matrix(
    expr: &Expr,
    wb: &WorkbookData,
    sheet_idx: usize,
) -> Result<(usize, usize, Vec<CellValue>), CellValue> {
    match expr {
        Expr::Range { sheet, start, end } => {
            let Some(si) = find_sheet_index(wb, sheet.as_deref(), sheet_idx) else {
                return Err(CellValue::Error(String::from("#REF!")));
            };
            let Ok((r0, r1, c0, c1)) = expand_range_coords(start, end, 1_048_576) else {
                return Err(CellValue::Error(String::from("#NUM!")));
            };
            let rows = (r1 - r0 + 1) as usize;
            let cols = (c1 - c0 + 1) as usize;
            let mut flat = Vec::with_capacity(rows * cols);
            let sh = &wb.sheets[si];
            for r in r0..=r1 {
                for c in c0..=c1 {
                    let cv = sh
                        .cells
                        .get(&CellCoord { row: r, col: c })
                        .map_or(CellValue::Empty, |cd| cd.value.clone());
                    flat.push(cv);
                }
            }
            Ok((rows, cols, flat))
        }
        _ => {
            let v = eval_expr(expr, wb, sheet_idx);
            Ok((1, 1, vec![v]))
        }
    }
}

fn eval_function(name: &str, args: &[Expr], wb: &WorkbookData, sheet_idx: usize) -> CellValue {
    match name {
        "SUM" => {
            let vals = match collect_arg_values(args, wb, sheet_idx) {
                Ok(v) => v,
                Err(e) => return e,
            };
            let mut acc = 0.0f64;
            for (v, from_range) in vals {
                let n = if from_range {
                    to_number_strict_in_range(&v, wb.date_1904)
                } else {
                    match to_number(&v, wb.date_1904) {
                        Some(x) => Some(x),
                        None => return CellValue::Error(String::from("#VALUE!")),
                    }
                };
                if let Some(x) = n {
                    acc += x;
                }
            }
            num_to_cell(acc)
        }
        "AVERAGE" | "AVG" => {
            let vals = match collect_arg_values(args, wb, sheet_idx) {
                Ok(v) => v,
                Err(e) => return e,
            };
            let mut acc = 0.0f64;
            let mut count = 0u64;
            for (v, from_range) in vals {
                let n = if from_range {
                    to_number_strict_in_range(&v, wb.date_1904)
                } else {
                    match to_number(&v, wb.date_1904) {
                        Some(x) => Some(x),
                        None => return CellValue::Error(String::from("#VALUE!")),
                    }
                };
                if let Some(x) = n {
                    acc += x;
                    count += 1;
                }
            }
            if count == 0 {
                CellValue::Error(String::from("#DIV/0!"))
            } else {
                num_to_cell(acc / (count as f64))
            }
        }
        "MIN" => eval_min_max(args, wb, sheet_idx, true),
        "MAX" => eval_min_max(args, wb, sheet_idx, false),
        "COUNT" => {
            let vals = match collect_arg_values(args, wb, sheet_idx) {
                Ok(v) => v,
                Err(_) => {
                    // COUNT ignores errors inside ranges in Excel.
                    let mut n = 0i64;
                    for a in args {
                        if let Ok((_, _, flat)) = eval_range_matrix(a, wb, sheet_idx) {
                            for v in flat {
                                if to_number_strict_in_range(&v, wb.date_1904).is_some() {
                                    n += 1;
                                }
                            }
                        }
                    }
                    return CellValue::Int(n);
                }
            };
            let mut cnt = 0i64;
            for (v, from_range) in vals {
                let is_num = if from_range {
                    to_number_strict_in_range(&v, wb.date_1904).is_some()
                } else {
                    !matches!(v, CellValue::Empty) && to_number(&v, wb.date_1904).is_some()
                };
                if is_num {
                    cnt += 1;
                }
            }
            CellValue::Int(cnt)
        }
        "COUNTA" => {
            let mut cnt = 0i64;
            for a in args {
                match eval_range_matrix(a, wb, sheet_idx) {
                    Ok((_, _, flat)) => {
                        for v in flat {
                            if !matches!(v, CellValue::Empty) {
                                cnt += 1;
                            }
                        }
                    }
                    Err(e) => return e,
                }
            }
            CellValue::Int(cnt)
        }
        "IF" => {
            if args.len() < 2 || args.len() > 3 {
                return CellValue::Error(String::from("#VALUE!"));
            }
            let cond = eval_expr(&args[0], wb, sheet_idx);
            if let CellValue::Error(_) = cond {
                return cond;
            }
            let Some(b) = to_bool(&cond, wb.date_1904) else {
                return CellValue::Error(String::from("#VALUE!"));
            };
            if b {
                eval_expr(&args[1], wb, sheet_idx)
            } else if args.len() == 3 {
                eval_expr(&args[2], wb, sheet_idx)
            } else {
                CellValue::Bool(false)
            }
        }
        "IFS" => {
            if args.is_empty() || !args.len().is_multiple_of(2) {
                return CellValue::Error(String::from("#VALUE!"));
            }
            for pair in args.chunks_exact(2) {
                let cond = eval_expr(&pair[0], wb, sheet_idx);
                if let CellValue::Error(_) = cond {
                    return cond;
                }
                let Some(b) = to_bool(&cond, wb.date_1904) else {
                    return CellValue::Error(String::from("#VALUE!"));
                };
                if b {
                    return eval_expr(&pair[1], wb, sheet_idx);
                }
            }
            CellValue::Error(String::from("#N/A"))
        }
        "IFERROR" => {
            if args.len() != 2 {
                return CellValue::Error(String::from("#VALUE!"));
            }
            let v = eval_expr(&args[0], wb, sheet_idx);
            if matches!(v, CellValue::Error(_)) {
                eval_expr(&args[1], wb, sheet_idx)
            } else {
                v
            }
        }
        "AND" => eval_and_or(args, wb, sheet_idx, true),
        "OR" => eval_and_or(args, wb, sheet_idx, false),
        "NOT" => {
            if args.len() != 1 {
                return CellValue::Error(String::from("#VALUE!"));
            }
            let v = eval_expr(&args[0], wb, sheet_idx);
            if let CellValue::Error(_) = v {
                return v;
            }
            match to_bool(&v, wb.date_1904) {
                Some(b) => CellValue::Bool(!b),
                None => CellValue::Error(String::from("#VALUE!")),
            }
        }
        "ABS" => {
            if args.len() != 1 {
                return CellValue::Error(String::from("#VALUE!"));
            }
            let v = eval_expr(&args[0], wb, sheet_idx);
            if let CellValue::Error(_) = v {
                return v;
            }
            match to_number(&v, wb.date_1904) {
                Some(n) => num_to_cell(n.abs()),
                None => CellValue::Error(String::from("#VALUE!")),
            }
        }
        "ROUND" => eval_round(args, wb, sheet_idx),
        "FLOOR" => eval_floor_ceil(args, wb, sheet_idx, true),
        "CEILING" => eval_floor_ceil(args, wb, sheet_idx, false),
        "LEN" => {
            if args.len() != 1 {
                return CellValue::Error(String::from("#VALUE!"));
            }
            let v = eval_expr(&args[0], wb, sheet_idx);
            if let CellValue::Error(_) = v {
                return v;
            }
            CellValue::Int(to_text(&v).chars().count() as i64)
        }
        "LEFT" => eval_left_right(args, wb, sheet_idx, true),
        "RIGHT" => eval_left_right(args, wb, sheet_idx, false),
        "MID" => eval_mid(args, wb, sheet_idx),
        "UPPER" => {
            if args.len() != 1 {
                return CellValue::Error(String::from("#VALUE!"));
            }
            let v = eval_expr(&args[0], wb, sheet_idx);
            if let CellValue::Error(_) = v {
                return v;
            }
            CellValue::Str(to_text(&v).to_uppercase())
        }
        "LOWER" => {
            if args.len() != 1 {
                return CellValue::Error(String::from("#VALUE!"));
            }
            let v = eval_expr(&args[0], wb, sheet_idx);
            if let CellValue::Error(_) = v {
                return v;
            }
            CellValue::Str(to_text(&v).to_lowercase())
        }
        "TRIM" => {
            if args.len() != 1 {
                return CellValue::Error(String::from("#VALUE!"));
            }
            let v = eval_expr(&args[0], wb, sheet_idx);
            if let CellValue::Error(_) = v {
                return v;
            }
            let s = to_text(&v);
            let mut out = String::new();
            let mut prev_space = true;
            for ch in s.chars() {
                if ch == ' ' {
                    if !prev_space {
                        out.push(' ');
                        prev_space = true;
                    }
                } else {
                    out.push(ch);
                    prev_space = false;
                }
            }
            if out.ends_with(' ') {
                out.pop();
            }
            CellValue::Str(out)
        }
        "CONCAT" | "CONCATENATE" => {
            let vals = match collect_arg_values(args, wb, sheet_idx) {
                Ok(v) => v,
                Err(e) => return e,
            };
            let mut out = String::new();
            for (v, _) in vals {
                out.push_str(&to_text(&v));
            }
            CellValue::Str(out)
        }
        "VLOOKUP" => eval_vlookup(args, wb, sheet_idx),
        "INDEX" => eval_index(args, wb, sheet_idx),
        "MATCH" => eval_match(args, wb, sheet_idx),
        "SUMIF" => eval_sumif(args, wb, sheet_idx),
        "COUNTIF" => eval_countif(args, wb, sheet_idx),
        _ => CellValue::Error(String::from("#NAME?")),
    }
}

fn eval_min_max(args: &[Expr], wb: &WorkbookData, sheet_idx: usize, is_min: bool) -> CellValue {
    let vals = match collect_arg_values(args, wb, sheet_idx) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let mut best: Option<f64> = None;
    for (v, from_range) in vals {
        let n = if from_range {
            to_number_strict_in_range(&v, wb.date_1904)
        } else {
            match to_number(&v, wb.date_1904) {
                Some(x) => Some(x),
                None => return CellValue::Error(String::from("#VALUE!")),
            }
        };
        if let Some(x) = n {
            best = Some(match best {
                None => x,
                Some(b) => {
                    if is_min {
                        b.min(x)
                    } else {
                        b.max(x)
                    }
                }
            });
        }
    }
    num_to_cell(best.unwrap_or(0.0))
}

fn eval_and_or(args: &[Expr], wb: &WorkbookData, sheet_idx: usize, is_and: bool) -> CellValue {
    let vals = match collect_arg_values(args, wb, sheet_idx) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let mut saw_any = false;
    let mut acc = is_and;
    for (v, from_range) in vals {
        let b = if from_range {
            match v {
                CellValue::Bool(b) => Some(b),
                CellValue::Int(i) => Some(i != 0),
                CellValue::Float(f) => Some(f != 0.0),
                _ => None,
            }
        } else {
            match to_bool(&v, wb.date_1904) {
                Some(b) => Some(b),
                None => return CellValue::Error(String::from("#VALUE!")),
            }
        };
        if let Some(bv) = b {
            saw_any = true;
            acc = if is_and { acc && bv } else { acc || bv };
        }
    }
    if !saw_any {
        CellValue::Error(String::from("#VALUE!"))
    } else {
        CellValue::Bool(acc)
    }
}

fn eval_round(args: &[Expr], wb: &WorkbookData, sheet_idx: usize) -> CellValue {
    if args.len() != 2 {
        return CellValue::Error(String::from("#VALUE!"));
    }
    let v0 = eval_expr(&args[0], wb, sheet_idx);
    let v1 = eval_expr(&args[1], wb, sheet_idx);
    if let CellValue::Error(_) = v0 {
        return v0;
    }
    if let CellValue::Error(_) = v1 {
        return v1;
    }
    let (Some(x), Some(d)) = (to_number(&v0, wb.date_1904), to_number(&v1, wb.date_1904)) else {
        return CellValue::Error(String::from("#VALUE!"));
    };
    let digits = f64_trunc(d) as i32;
    let factor = pow10_f64(digits.abs());
    let out = if digits >= 0 {
        f64_round(x * factor) / factor
    } else {
        f64_round(x / factor) * factor
    };
    num_to_cell(out)
}

fn eval_floor_ceil(
    args: &[Expr],
    wb: &WorkbookData,
    sheet_idx: usize,
    is_floor: bool,
) -> CellValue {
    if args.is_empty() || args.len() > 2 {
        return CellValue::Error(String::from("#VALUE!"));
    }
    let v0 = eval_expr(&args[0], wb, sheet_idx);
    if let CellValue::Error(_) = v0 {
        return v0;
    }
    let Some(x) = to_number(&v0, wb.date_1904) else {
        return CellValue::Error(String::from("#VALUE!"));
    };
    let sig = if args.len() == 2 {
        let v1 = eval_expr(&args[1], wb, sheet_idx);
        if let CellValue::Error(_) = v1 {
            return v1;
        }
        match to_number(&v1, wb.date_1904) {
            Some(s) => s,
            None => return CellValue::Error(String::from("#VALUE!")),
        }
    } else {
        1.0
    };
    if sig == 0.0 {
        return if is_floor {
            CellValue::Error(String::from("#DIV/0!"))
        } else {
            CellValue::Int(0)
        };
    }
    if (x > 0.0 && sig < 0.0) || (x < 0.0 && sig > 0.0 && args.len() == 2) {
        // Allow negative x with positive significance (Excel CEILING.MATH/FLOOR.MATH)
        // Only error when positive x with negative significance.
        if x > 0.0 && sig < 0.0 {
            return CellValue::Error(String::from("#NUM!"));
        }
    }
    let q = x / sig;
    let rounded = if is_floor { f64_floor(q) } else { f64_ceil(q) };
    num_to_cell(rounded * sig)
}

fn eval_left_right(args: &[Expr], wb: &WorkbookData, sheet_idx: usize, is_left: bool) -> CellValue {
    if args.is_empty() || args.len() > 2 {
        return CellValue::Error(String::from("#VALUE!"));
    }
    let v0 = eval_expr(&args[0], wb, sheet_idx);
    if let CellValue::Error(_) = v0 {
        return v0;
    }
    let s = to_text(&v0);
    let n = if args.len() == 2 {
        let v1 = eval_expr(&args[1], wb, sheet_idx);
        if let CellValue::Error(_) = v1 {
            return v1;
        }
        let Some(nf) = to_number(&v1, wb.date_1904) else {
            return CellValue::Error(String::from("#VALUE!"));
        };
        if nf < 0.0 {
            return CellValue::Error(String::from("#VALUE!"));
        }
        f64_trunc(nf) as usize
    } else {
        1
    };
    if is_left {
        CellValue::Str(s.chars().take(n).collect())
    } else {
        let total = s.chars().count();
        let skip = total.saturating_sub(n);
        CellValue::Str(s.chars().skip(skip).collect())
    }
}

fn eval_mid(args: &[Expr], wb: &WorkbookData, sheet_idx: usize) -> CellValue {
    if args.len() != 3 {
        return CellValue::Error(String::from("#VALUE!"));
    }
    let v0 = eval_expr(&args[0], wb, sheet_idx);
    let v1 = eval_expr(&args[1], wb, sheet_idx);
    let v2 = eval_expr(&args[2], wb, sheet_idx);
    for v in [&v0, &v1, &v2] {
        if let CellValue::Error(_) = v {
            return v.clone();
        }
    }
    let (Some(start_f), Some(len_f)) = (to_number(&v1, wb.date_1904), to_number(&v2, wb.date_1904))
    else {
        return CellValue::Error(String::from("#VALUE!"));
    };
    let start = f64_trunc(start_f) as i64;
    let len = f64_trunc(len_f) as i64;
    if start < 1 || len < 0 {
        return CellValue::Error(String::from("#VALUE!"));
    }
    let s = to_text(&v0);
    CellValue::Str(
        s.chars()
            .skip((start - 1) as usize)
            .take(len as usize)
            .collect(),
    )
}

fn eval_vlookup(args: &[Expr], wb: &WorkbookData, sheet_idx: usize) -> CellValue {
    if args.len() < 3 || args.len() > 4 {
        return CellValue::Error(String::from("#VALUE!"));
    }
    let needle = eval_expr(&args[0], wb, sheet_idx);
    if let CellValue::Error(_) = needle {
        return needle;
    }
    let (rows, cols, flat) = match eval_range_matrix(&args[1], wb, sheet_idx) {
        Ok(m) => m,
        Err(e) => return e,
    };
    let col_v = eval_expr(&args[2], wb, sheet_idx);
    if let CellValue::Error(_) = col_v {
        return col_v;
    }
    let Some(col_f) = to_number(&col_v, wb.date_1904) else {
        return CellValue::Error(String::from("#VALUE!"));
    };
    let col_idx = f64_trunc(col_f) as i64;
    if col_idx < 1 {
        return CellValue::Error(String::from("#VALUE!"));
    }
    if (col_idx as usize) > cols {
        return CellValue::Error(String::from("#REF!"));
    }
    let approx = if args.len() == 4 {
        let av = eval_expr(&args[3], wb, sheet_idx);
        if let CellValue::Error(_) = av {
            return av;
        }
        match to_bool(&av, wb.date_1904) {
            Some(b) => b,
            None => return CellValue::Error(String::from("#VALUE!")),
        }
    } else {
        true
    };
    let target_col = (col_idx - 1) as usize;
    if !approx {
        for r in 0..rows {
            let key = &flat[r * cols];
            if compare_cell_values(key, &needle, wb.date_1904) == core::cmp::Ordering::Equal {
                return flat[r * cols + target_col].clone();
            }
        }
        CellValue::Error(String::from("#N/A"))
    } else {
        let mut best: Option<usize> = None;
        for r in 0..rows {
            let key = &flat[r * cols];
            if compare_cell_values(key, &needle, wb.date_1904) != core::cmp::Ordering::Greater {
                best = Some(r);
            } else {
                break;
            }
        }
        match best {
            Some(r) => flat[r * cols + target_col].clone(),
            None => CellValue::Error(String::from("#N/A")),
        }
    }
}

fn eval_index(args: &[Expr], wb: &WorkbookData, sheet_idx: usize) -> CellValue {
    if args.len() < 2 || args.len() > 3 {
        return CellValue::Error(String::from("#VALUE!"));
    }
    let (rows, cols, flat) = match eval_range_matrix(&args[0], wb, sheet_idx) {
        Ok(m) => m,
        Err(e) => return e,
    };
    let rv = eval_expr(&args[1], wb, sheet_idx);
    if let CellValue::Error(_) = rv {
        return rv;
    }
    let Some(rf) = to_number(&rv, wb.date_1904) else {
        return CellValue::Error(String::from("#VALUE!"));
    };
    let row_1 = f64_trunc(rf) as i64;
    let col_1 = if args.len() == 3 {
        let cv = eval_expr(&args[2], wb, sheet_idx);
        if let CellValue::Error(_) = cv {
            return cv;
        }
        match to_number(&cv, wb.date_1904) {
            Some(cf) => f64_trunc(cf) as i64,
            None => return CellValue::Error(String::from("#VALUE!")),
        }
    } else if rows == 1 {
        // 1D horizontal range: INDEX(A1:E1, 3) indexes column 3
        return if row_1 >= 1 && (row_1 as usize) <= cols {
            flat[(row_1 - 1) as usize].clone()
        } else {
            CellValue::Error(String::from("#REF!"))
        };
    } else {
        1
    };
    if row_1 < 1 || col_1 < 1 || (row_1 as usize) > rows || (col_1 as usize) > cols {
        return CellValue::Error(String::from("#REF!"));
    }
    flat[(row_1 - 1) as usize * cols + (col_1 - 1) as usize].clone()
}

fn eval_match(args: &[Expr], wb: &WorkbookData, sheet_idx: usize) -> CellValue {
    if args.len() < 2 || args.len() > 3 {
        return CellValue::Error(String::from("#VALUE!"));
    }
    let needle = eval_expr(&args[0], wb, sheet_idx);
    if let CellValue::Error(_) = needle {
        return needle;
    }
    let (rows, cols, flat) = match eval_range_matrix(&args[1], wb, sheet_idx) {
        Ok(m) => m,
        Err(e) => return e,
    };
    if rows > 1 && cols > 1 {
        return CellValue::Error(String::from("#N/A"));
    }
    let match_type = if args.len() == 3 {
        let mv = eval_expr(&args[2], wb, sheet_idx);
        if let CellValue::Error(_) = mv {
            return mv;
        }
        match to_number(&mv, wb.date_1904) {
            Some(mf) => f64_trunc(mf) as i64,
            None => return CellValue::Error(String::from("#VALUE!")),
        }
    } else {
        1
    };
    match match_type {
        0 => {
            for (i, item) in flat.iter().enumerate() {
                if compare_cell_values(item, &needle, wb.date_1904) == core::cmp::Ordering::Equal {
                    return CellValue::Int((i + 1) as i64);
                }
            }
            CellValue::Error(String::from("#N/A"))
        }
        mt if mt > 0 => {
            let mut best: Option<usize> = None;
            for (i, item) in flat.iter().enumerate() {
                if compare_cell_values(item, &needle, wb.date_1904) != core::cmp::Ordering::Greater
                {
                    best = Some(i + 1);
                } else {
                    break;
                }
            }
            best.map_or_else(
                || CellValue::Error(String::from("#N/A")),
                |i| CellValue::Int(i as i64),
            )
        }
        _ => {
            let mut best: Option<usize> = None;
            for (i, item) in flat.iter().enumerate() {
                if compare_cell_values(item, &needle, wb.date_1904) != core::cmp::Ordering::Less {
                    best = Some(i + 1);
                } else {
                    break;
                }
            }
            best.map_or_else(
                || CellValue::Error(String::from("#N/A")),
                |i| CellValue::Int(i as i64),
            )
        }
    }
}

fn matches_criteria(val: &CellValue, crit: &CellValue, date_1904: bool) -> bool {
    use core::cmp::Ordering;
    if let CellValue::Str(s) = crit {
        let (op, rhs_str) = if let Some(r) = s.strip_prefix(">=") {
            (BinaryOp::Ge, r)
        } else if let Some(r) = s.strip_prefix("<=") {
            (BinaryOp::Le, r)
        } else if let Some(r) = s.strip_prefix("<>") {
            (BinaryOp::Ne, r)
        } else if let Some(r) = s.strip_prefix('>') {
            (BinaryOp::Gt, r)
        } else if let Some(r) = s.strip_prefix('<') {
            (BinaryOp::Lt, r)
        } else if let Some(r) = s.strip_prefix('=') {
            (BinaryOp::Eq, r)
        } else {
            return compare_cell_values(val, crit, date_1904) == Ordering::Equal;
        };
        let rhs_val = if let Ok(n) = rhs_str.trim().parse::<f64>() {
            num_to_cell(n)
        } else {
            CellValue::Str(rhs_str.to_string())
        };
        let ord = compare_cell_values(val, &rhs_val, date_1904);
        return match op {
            BinaryOp::Eq => ord == Ordering::Equal,
            BinaryOp::Ne => ord != Ordering::Equal,
            BinaryOp::Lt => ord == Ordering::Less,
            BinaryOp::Le => ord != Ordering::Greater,
            BinaryOp::Gt => ord == Ordering::Greater,
            BinaryOp::Ge => ord != Ordering::Less,
            _ => false,
        };
    }
    compare_cell_values(val, crit, date_1904) == Ordering::Equal
}

fn eval_countif(args: &[Expr], wb: &WorkbookData, sheet_idx: usize) -> CellValue {
    if args.len() != 2 {
        return CellValue::Error(String::from("#VALUE!"));
    }
    let (_, _, flat) = match eval_range_matrix(&args[0], wb, sheet_idx) {
        Ok(m) => m,
        Err(e) => return e,
    };
    let crit = eval_expr(&args[1], wb, sheet_idx);
    if let CellValue::Error(_) = crit {
        return crit;
    }
    let cnt = flat
        .iter()
        .filter(|v| matches_criteria(v, &crit, wb.date_1904))
        .count();
    CellValue::Int(cnt as i64)
}

fn eval_sumif(args: &[Expr], wb: &WorkbookData, sheet_idx: usize) -> CellValue {
    if args.len() < 2 || args.len() > 3 {
        return CellValue::Error(String::from("#VALUE!"));
    }
    let (_, _, crit_flat) = match eval_range_matrix(&args[0], wb, sheet_idx) {
        Ok(m) => m,
        Err(e) => return e,
    };
    let crit = eval_expr(&args[1], wb, sheet_idx);
    if let CellValue::Error(_) = crit {
        return crit;
    }
    let sum_flat = if args.len() == 3 {
        match eval_range_matrix(&args[2], wb, sheet_idx) {
            Ok((_, _, f)) => f,
            Err(e) => return e,
        }
    } else {
        crit_flat.clone()
    };
    let mut acc = 0.0f64;
    for (cv, sv) in crit_flat.iter().zip(sum_flat.iter()) {
        if matches_criteria(cv, &crit, wb.date_1904)
            && let Some(n) = to_number_strict_in_range(sv, wb.date_1904)
        {
            acc += n;
        }
    }
    num_to_cell(acc)
}

fn pow10_f64(exp: i32) -> f64 {
    let mut acc = 1.0f64;
    let mut base = 10.0f64;
    let mut e = exp.unsigned_abs();
    while e > 0 {
        if (e & 1) != 0 {
            acc *= base;
        }
        base *= base;
        e >>= 1;
    }
    acc
}

/// Pure `no_std` IEEE-754 power `base^exp` supporting integer and fractional exponents.
fn f64_pow(base: f64, exp: f64) -> Option<f64> {
    if !base.is_finite() || !exp.is_finite() {
        return None;
    }
    if exp == 0.0 {
        return Some(1.0);
    }
    if base == 0.0 {
        return if exp > 0.0 { Some(0.0) } else { None };
    }
    if f64_trunc(exp) == exp && exp.abs() <= 1_000_000.0 {
        let mut e = exp.abs() as u64;
        let mut acc = 1.0f64;
        let mut b = base;
        while e > 0 {
            if (e & 1) != 0 {
                acc *= b;
            }
            b *= b;
            e >>= 1;
        }
        let res = if exp < 0.0 { 1.0 / acc } else { acc };
        return res.is_finite().then_some(res);
    }
    if base < 0.0 {
        return None;
    }
    let res = f64_exp(exp * f64_ln(base)?);
    res.is_finite().then_some(res)
}

fn f64_ln(x: f64) -> Option<f64> {
    if x <= 0.0 || !x.is_finite() {
        return None;
    }
    let bits = x.to_bits();
    let exp = (((bits >> 52) & 0x7FF) as i32) - 1023;
    let mant = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | (1023u64 << 52));
    // atanh series for ln(mant) = 2 * sum_{k=0..} t^(2k+1)/(2k+1), t = (mant - 1)/(mant + 1)
    let t = (mant - 1.0) / (mant + 1.0);
    let t2 = t * t;
    let mut term = t;
    let mut sum = 0.0;
    for k in 0..16u32 {
        sum += term / f64::from(2 * k + 1);
        term *= t2;
    }
    Some(2.0 * sum + f64::from(exp) * core::f64::consts::LN_2)
}

fn f64_exp(x: f64) -> f64 {
    if x > 709.78 {
        return f64::INFINITY;
    }
    if x < -745.0 {
        return 0.0;
    }
    let k = f64_round(x / core::f64::consts::LN_2) as i32;
    let r = x - f64::from(k) * core::f64::consts::LN_2;
    let mut term = 1.0f64;
    let mut sum = 1.0f64;
    for n in 1..22u32 {
        term *= r / f64::from(n);
        sum += term;
    }
    // Scale by 2^k
    let scale_bits = ((1023i64 + i64::from(k)) as u64) << 52;
    sum * f64::from_bits(scale_bits)
}

/// Collects all cell coordinates referenced by `expr` within `wb`.
fn collect_expr_deps(
    expr: &Expr,
    wb: &WorkbookData,
    cur_sheet: usize,
    out: &mut BTreeSet<(usize, CellCoord)>,
) {
    match expr {
        Expr::Cell(cref) => {
            if let Some(si) = find_sheet_index(wb, cref.sheet.as_deref(), cur_sheet) {
                out.insert((
                    si,
                    CellCoord {
                        row: cref.row,
                        col: cref.col,
                    },
                ));
            }
        }
        Expr::Range { sheet, start, end } => {
            if let Some(si) = find_sheet_index(wb, sheet.as_deref(), cur_sheet)
                && let Ok((r0, r1, c0, c1)) = expand_range_coords(start, end, 65_536)
            {
                for r in r0..=r1 {
                    for c in c0..=c1 {
                        out.insert((si, CellCoord { row: r, col: c }));
                    }
                }
            }
        }
        Expr::Unary { expr, .. } => collect_expr_deps(expr, wb, cur_sheet, out),
        Expr::Binary { lhs, rhs, .. } => {
            collect_expr_deps(lhs, wb, cur_sheet, out);
            collect_expr_deps(rhs, wb, cur_sheet, out);
        }
        Expr::Call { args, .. } => {
            for a in args {
                collect_expr_deps(a, wb, cur_sheet, out);
            }
        }
        Expr::Number(_) | Expr::Str(_) | Expr::Bool(_) | Expr::Error(_) => {}
    }
}

/// Performs dependency-DAG topological recalculation over all formula cells (when `dirty == None`)
/// or only over `dirty` cells and their transitive dependents (when `dirty == Some(...)`).
///
/// Updates cached [`CellData::value`] fields in-place, detects dependency cycles cleanly (setting
/// `#CYCLE!` error values), and returns a [`RecalcReport`] listing updated and cyclic cells.
pub fn recalculate_workbook(
    wb: &mut WorkbookData,
    dirty: Option<&[(usize, CellCoord)]>,
    limits: &SheetLimits,
) -> Result<RecalcReport, SheetError> {
    type NodeKey = (usize, CellCoord);

    // 1. Parse all formula cells across the workbook and build dependency edges.
    let mut parsed: BTreeMap<NodeKey, Result<Expr, ()>> = BTreeMap::new();
    let mut deps_of: BTreeMap<NodeKey, BTreeSet<NodeKey>> = BTreeMap::new();
    let mut rev_adj: BTreeMap<NodeKey, Vec<NodeKey>> = BTreeMap::new();

    for (si, sheet) in wb.sheets.iter().enumerate() {
        for (&coord, cell) in &sheet.cells {
            if let Some(ref ftext) = cell.formula {
                let key = (si, coord);
                match parse_formula(ftext, limits.max_formula_depth) {
                    Ok(ast) => {
                        let mut deps = BTreeSet::new();
                        collect_expr_deps(&ast, wb, si, &mut deps);
                        for &d in &deps {
                            rev_adj.entry(d).or_default().push(key);
                        }
                        deps_of.insert(key, deps);
                        parsed.insert(key, Ok(ast));
                    }
                    Err(_) => {
                        deps_of.insert(key, BTreeSet::new());
                        parsed.insert(key, Err(()));
                    }
                }
            }
        }
    }

    if parsed.is_empty() {
        return Ok(RecalcReport::default());
    }

    // 2. Determine the target set of formula cells to recalculate.
    let target: BTreeSet<NodeKey> = match dirty {
        None => parsed.keys().copied().collect(),
        Some(seeds) => {
            let mut visited: BTreeSet<NodeKey> = BTreeSet::new();
            let mut queue: VecDeque<NodeKey> = VecDeque::new();
            for &seed in seeds {
                if visited.insert(seed) {
                    queue.push_back(seed);
                }
            }
            while let Some(cur) = queue.pop_front() {
                if let Some(dependents) = rev_adj.get(&cur) {
                    for &dep in dependents {
                        if visited.insert(dep) {
                            queue.push_back(dep);
                        }
                    }
                }
            }
            visited
                .into_iter()
                .filter(|k| parsed.contains_key(k))
                .collect()
        }
    };

    if target.is_empty() {
        return Ok(RecalcReport::default());
    }

    // 3. Kahn's topological sort over `target`.
    let mut in_deg: BTreeMap<NodeKey, usize> = BTreeMap::new();
    let mut sub_rev: BTreeMap<NodeKey, Vec<NodeKey>> = BTreeMap::new();
    for &node in &target {
        let mut deg = 0usize;
        if let Some(ds) = deps_of.get(&node) {
            for &d in ds {
                if target.contains(&d) {
                    deg += 1;
                    sub_rev.entry(d).or_default().push(node);
                }
            }
        }
        in_deg.insert(node, deg);
    }

    let mut ready: VecDeque<NodeKey> = in_deg
        .iter()
        .filter(|&(_, &deg)| deg == 0)
        .map(|(&k, _)| k)
        .collect();

    let mut report = RecalcReport::default();
    let mut evaluated: BTreeSet<NodeKey> = BTreeSet::new();

    while let Some(node) = ready.pop_front() {
        evaluated.insert(node);
        let new_val = match parsed.get(&node) {
            Some(Ok(ast)) => eval_expr(ast, wb, node.0),
            _ => CellValue::Error(String::from("#VALUE!")),
        };
        if let Some(cell) = wb.sheets[node.0].cells.get_mut(&node.1) {
            cell.value = new_val;
        } else {
            wb.sheets[node.0].cells.insert(
                node.1,
                CellData {
                    value: new_val,
                    formula: None,
                    style_id: None,
                },
            );
        }
        report.updated.push(node);

        if let Some(nexts) = sub_rev.get(&node) {
            for &nxt in nexts {
                if let Some(d) = in_deg.get_mut(&nxt) {
                    *d = d.saturating_sub(1);
                    if *d == 0 {
                        ready.push_back(nxt);
                    }
                }
            }
        }
    }

    // 4. Any node remaining in `target \ evaluated` is involved in or blocked by a cycle.
    for &node in &target {
        if !evaluated.contains(&node) {
            if let Some(cell) = wb.sheets[node.0].cells.get_mut(&node.1) {
                cell.value = CellValue::Error(String::from("#CYCLE!"));
            }
            report.cycles.push(node);
            report.updated.push(node);
        }
    }

    Ok(report)
}
