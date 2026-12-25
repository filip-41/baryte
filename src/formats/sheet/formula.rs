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
use alloc::vec::Vec;
use core::cmp::Ordering;

use super::dates::{
    date32_to_excel_serial, f64_ceil, f64_floor, f64_round, f64_trunc, format_date32_iso,
    format_timestamp_us_iso, timestamp_us_to_excel_serial,
};
use super::{
    CellCoord, CellData, CellValue, SheetError, SheetLimits, WorkbookData, col_to_letters,
    letters_to_col,
};

const MAX_FORMULA_NODES: usize = 4096;
const MAX_EVAL_CALL_DEPTH: usize = 128;
const MAX_LOOKUP_SCAN: usize = 1_048_576;
const MAX_DAG_EDGES: usize = 2_000_000;
const MAX_FORMULA_STR_BYTES: usize = 65_536;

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

fn drain_expr_children(expr: &mut Expr, stack: &mut Vec<Expr>) {
    match expr {
        Expr::Unary { expr: inner, .. } => {
            stack.push(core::mem::replace(inner.as_mut(), Expr::Number(0.0)));
        }
        Expr::Binary { lhs, rhs, .. } => {
            stack.push(core::mem::replace(lhs.as_mut(), Expr::Number(0.0)));
            stack.push(core::mem::replace(rhs.as_mut(), Expr::Number(0.0)));
        }
        Expr::Call { args, .. } => stack.extend(core::mem::take(args)),
        _ => {}
    }
}

impl Drop for Expr {
    fn drop(&mut self) {
        let mut stack = Vec::new();
        drain_expr_children(self, &mut stack);
        while let Some(mut node) = stack.pop() {
            drain_expr_children(&mut node, &mut stack);
        }
    }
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

#[inline]
fn take_while(b: &[u8], i: &mut usize, pred: fn(u8) -> bool) {
    while *i < b.len() && pred(b[*i]) {
        *i += 1;
    }
}

fn scan_number_literal(bytes: &[u8], i: &mut usize) {
    take_while(bytes, i, |c| c.is_ascii_digit());
    if bytes.get(*i) == Some(&b'.') {
        *i += 1;
        take_while(bytes, i, |c| c.is_ascii_digit());
    }
    if matches!(bytes.get(*i), Some(b'e' | b'E')) {
        let save = *i;
        *i += 1;
        *i += usize::from(matches!(bytes.get(*i), Some(b'+' | b'-')));
        let ds = *i;
        take_while(bytes, i, |c| c.is_ascii_digit());
        if *i == ds {
            *i = save;
        }
    }
}

fn scan_quoted(s: &str, i: &mut usize, q: u8, mut unescaped: Option<&mut String>) -> bool {
    let b = s.as_bytes();
    *i += 1;
    while *i < b.len() {
        if b[*i] == q {
            if b.get(*i + 1) == Some(&q) {
                if let Some(ref mut out) = unescaped {
                    out.push(q as char);
                }
                *i += 2;
                continue;
            }
            *i += 1;
            return true;
        }
        let ch = s[*i..].chars().next().unwrap();
        if let Some(ref mut out) = unescaped {
            out.push(ch);
        }
        *i += ch.len_utf8();
    }
    false
}

/// Normalizes an ODS OpenFormula (`of:=...` / `oooc:=...` with `[.A1:.B5]` / `[$Sheet2.A1]`) or
/// Excel formula string into canonical Excel formula syntax (without leading `=`).
#[must_use]
pub fn normalize_formula(raw: &str) -> String {
    let mut s = raw.trim();
    if let Some(rest) = s.strip_prefix("of:").or_else(|| s.strip_prefix("oooc:")) {
        s = rest.trim_start();
    }
    s = s.strip_prefix('=').map_or(s, str::trim_start);
    if !s.contains('[') && !s.contains(';') {
        return s.to_string();
    }
    let (bytes, mut out, mut i) = (s.as_bytes(), String::with_capacity(s.len()), 0usize);
    while i < bytes.len() {
        match bytes[i] {
            b'"' => {
                let start = i;
                let _ = scan_quoted(s, &mut i, b'"', None);
                out.push_str(&s[start..i]);
            }
            b';' => {
                out.push(',');
                i += 1;
            }
            b'[' if s[i + 1..].contains(']') => {
                let rel = s[i + 1..].find(']').unwrap();
                let inner = &s[i + 1..i + 1 + rel];
                if let Some((l, r)) = inner.split_once(':') {
                    translate_ods_part(l, &mut out, true);
                    out.push(':');
                    translate_ods_part(r, &mut out, false);
                } else {
                    translate_ods_part(inner, &mut out, true);
                }
                i += rel + 2;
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

fn translate_ods_part(part: &str, out: &mut String, emit_sheet: bool) {
    let p = part.trim();
    if let Some(rest) = p.strip_prefix('.') {
        out.push_str(rest);
        return;
    }
    let (b, mut i, mut dot) = (p.as_bytes(), 0usize, None);
    while i < b.len() {
        if b[i] == b'\'' {
            let _ = scan_quoted(p, &mut i, b'\'', None);
        } else if b[i] == b'.' {
            dot = Some(i);
            break;
        } else {
            i += p[i..].chars().next().unwrap().len_utf8();
        }
    }
    if let Some(d) = dot {
        let sheet = p[..d].trim().trim_start_matches('$');
        if emit_sheet && !sheet.is_empty() {
            out.push_str(sheet);
            out.push('!');
        }
        out.push_str(&p[d + 1..]);
    } else {
        out.push_str(p);
    }
}

/// Serializes a canonical Excel formula body (without leading `=`) into ODF 1.2 OpenFormula
/// syntax (without `of:=` prefix).
#[must_use]
pub(crate) fn excel_to_openformula(formula: &str) -> String {
    let (b, mut out, mut i) = (
        formula.as_bytes(),
        String::with_capacity(formula.len() + 16),
        0,
    );
    while i < b.len() {
        match b[i] {
            b'"' => {
                let start = i;
                let _ = scan_quoted(formula, &mut i, b'"', None);
                out.push_str(&formula[start..i]);
            }
            b',' => {
                out.push(';');
                i += 1;
            }
            b'\'' => {
                let start = i;
                let _ = scan_quoted(formula, &mut i, b'\'', None);
                let qsh = &formula[start..i];
                if b.get(i) == Some(&b'!') {
                    i += 1;
                    emit_ods_ref_from(formula, &mut i, Some(qsh), None, &mut out);
                } else {
                    out.push_str(qsh);
                }
            }
            c if c.is_ascii_digit()
                || (c == b'.' && b.get(i + 1).is_some_and(u8::is_ascii_digit)) =>
            {
                let start = i;
                scan_number_literal(b, &mut i);
                out.push_str(&formula[start..i]);
            }
            c if c.is_ascii_alphabetic() || c == b'$' || c == b'_' => {
                let start = i;
                take_while(b, &mut i, |x| {
                    x.is_ascii_alphanumeric() || matches!(x, b'$' | b'_')
                });
                let tok = &formula[start..i];
                if b.get(i) == Some(&b'!') {
                    i += 1;
                    emit_ods_ref_from(formula, &mut i, Some(tok), None, &mut out);
                } else if b.get(i) != Some(&b'(') && parse_cell_ref_token(tok, None).is_some() {
                    emit_ods_ref_from(formula, &mut i, None, Some(tok), &mut out);
                } else {
                    out.push_str(tok);
                }
            }
            _ => {
                let ch = formula[i..].chars().next().unwrap();
                out.push(ch);
                i += ch.len_utf8();
            }
        }
    }
    out
}

fn emit_ods_ref_from(
    formula: &str,
    i: &mut usize,
    sheet: Option<&str>,
    pre_c1: Option<&str>,
    out: &mut String,
) {
    let b = formula.as_bytes();
    let is_ref_ch = |x: u8| x.is_ascii_alphanumeric() || x == b'$';
    let c1 = pre_c1.unwrap_or_else(|| {
        let s = *i;
        take_while(b, i, is_ref_ch);
        &formula[s..*i]
    });
    if parse_cell_ref_token(c1, None).is_none() {
        if let Some(sh) = sheet {
            out.push_str(sh);
            out.push('!');
        }
        out.push_str(c1);
        return;
    }
    let mut c2 = None;
    if b.get(*i) == Some(&b':') {
        let save = *i;
        *i += 1;
        if b.get(*i) == Some(&b'\'') {
            let _ = scan_quoted(formula, i, b'\'', None);
            *i += usize::from(b.get(*i) == Some(&b'!'));
        }
        let mut s2 = *i;
        take_while(b, i, |x| {
            x.is_ascii_alphanumeric() || matches!(x, b'$' | b'_')
        });
        if b.get(*i) == Some(&b'!') {
            *i += 1;
            s2 = *i;
            take_while(b, i, is_ref_ch);
        }
        if parse_cell_ref_token(&formula[s2..*i], None).is_some() {
            c2 = Some(&formula[s2..*i]);
        } else {
            *i = save;
        }
    }
    out.push('[');
    if let Some(sh) = sheet {
        out.push_str(sh);
    }
    out.push('.');
    out.push_str(c1);
    if let Some(e) = c2 {
        out.push_str(":.");
        out.push_str(e);
    }
    out.push(']');
}

fn lex_formula(src: &str) -> Result<Vec<Token>, SheetError> {
    let (bytes, mut tokens, mut i) = (src.as_bytes(), Vec::new(), 0usize);
    while i < bytes.len() {
        if tokens.len() >= MAX_FORMULA_NODES * 2 {
            return Err(SheetError::LimitExceeded(
                "formula exceeds maximum allowed token count",
            ));
        }
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        let tok = match b {
            b'(' => Token::LParen,
            b')' => Token::RParen,
            b',' => Token::Comma,
            b':' => Token::Colon,
            b'!' => Token::Bang,
            b'+' => Token::Plus,
            b'-' => Token::Minus,
            b'*' => Token::Star,
            b'/' => Token::Slash,
            b'^' => Token::Caret,
            b'&' => Token::Amp,
            b'%' => Token::Percent,
            b'=' => Token::Eq,
            b'<' | b'>' => {
                let (tok, step) = match (b, bytes.get(i + 1)) {
                    (b'<', Some(b'>')) => (Token::Ne, 2),
                    (b'<', Some(b'=')) => (Token::Le, 2),
                    (b'<', _) => (Token::Lt, 1),
                    (b'>', Some(b'=')) => (Token::Ge, 2),
                    _ => (Token::Gt, 1),
                };
                tokens.push(tok);
                i += step;
                continue;
            }
            b'"' | b'\'' => {
                let mut s = String::new();
                if !scan_quoted(src, &mut i, b, Some(&mut s)) {
                    return Err(SheetError::Formula(
                        "unterminated quoted literal in formula",
                    ));
                }
                tokens.push(if b == b'"' {
                    Token::Str(s)
                } else {
                    Token::QuotedSheet(s)
                });
                continue;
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
                continue;
            }
            b'0'..=b'9' | b'.' => {
                let start = i;
                scan_number_literal(bytes, &mut i);
                let num = src[start..i]
                    .parse::<f64>()
                    .map_err(|_| SheetError::Formula("invalid numeric literal in formula"))?;
                tokens.push(Token::Number(num));
                continue;
            }
            _ if b.is_ascii_alphabetic() || b == b'$' || b == b'_' => {
                let start = i;
                take_while(bytes, &mut i, |c| {
                    c.is_ascii_alphanumeric() || matches!(c, b'$' | b'_' | b'.')
                });
                let id = &src[start..i];
                tokens.push(if id.eq_ignore_ascii_case("TRUE") {
                    Token::Bool(true)
                } else if id.eq_ignore_ascii_case("FALSE") {
                    Token::Bool(false)
                } else {
                    Token::Ident(id.to_string())
                });
                continue;
            }
            _ => return Err(SheetError::Formula("unexpected character in formula")),
        };
        tokens.push(tok);
        i += 1;
    }
    tokens.push(Token::Eof);
    Ok(tokens)
}

/// Parses a single A1 reference token (`A1`, `$A$1`, `$A1`, `A$1`) into a [`CellRef`].
pub(crate) fn parse_cell_ref_token(s: &str, sheet: Option<String>) -> Option<CellRef> {
    let (b, mut i) = (s.as_bytes(), 0usize);
    let abs_col = b.get(i) == Some(&b'$');
    i += usize::from(abs_col);
    let cs = i;
    take_while(b, &mut i, |c| c.is_ascii_alphabetic());
    if i == cs || i - cs > 3 {
        return None;
    }
    let col = letters_to_col(&s[cs..i])?;
    if col >= super::DEFAULT_MAX_COLS as u32 {
        return None;
    }
    let abs_row = b.get(i) == Some(&b'$');
    i += usize::from(abs_row);
    let rs = i;
    take_while(b, &mut i, |c| c.is_ascii_digit());
    if i == rs || i != b.len() {
        return None;
    }
    let row_1 = s[rs..].parse::<u32>().ok()?;
    if row_1 == 0 || row_1 > super::DEFAULT_MAX_ROWS as u32 {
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

fn binop_prec(tok: &Token) -> Option<(BinaryOp, u8)> {
    Some(match tok {
        Token::Eq => (BinaryOp::Eq, 1),
        Token::Ne => (BinaryOp::Ne, 1),
        Token::Lt => (BinaryOp::Lt, 1),
        Token::Le => (BinaryOp::Le, 1),
        Token::Gt => (BinaryOp::Gt, 1),
        Token::Ge => (BinaryOp::Ge, 1),
        Token::Amp => (BinaryOp::Concat, 2),
        Token::Plus => (BinaryOp::Add, 3),
        Token::Minus => (BinaryOp::Sub, 3),
        Token::Star => (BinaryOp::Mul, 4),
        Token::Slash => (BinaryOp::Div, 4),
        Token::Caret => (BinaryOp::Pow, 5),
        _ => return None,
    })
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    depth: usize,
    max_depth: usize,
    nodes: usize,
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

    fn bump(&mut self) -> Result<(), SheetError> {
        self.nodes += 1;
        if self.nodes > MAX_FORMULA_NODES {
            Err(SheetError::LimitExceeded(
                "formula exceeds maximum allowed AST node count",
            ))
        } else {
            Ok(())
        }
    }

    fn parse_expr(&mut self) -> Result<Expr, SheetError> {
        self.depth += 1;
        if self.depth > self.max_depth {
            return Err(SheetError::LimitExceeded(
                "formula expression nesting depth exceeded",
            ));
        }
        let res = self.parse_binop(1);
        self.depth -= 1;
        res
    }

    fn parse_binop(&mut self, min_prec: u8) -> Result<Expr, SheetError> {
        let mut lhs = self.parse_unary()?;
        while let Some((op, prec)) = binop_prec(self.peek())
            && prec >= min_prec
        {
            self.next_tok();
            self.bump()?;
            let rhs = self.parse_binop(prec + 1)?;
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Expr, SheetError> {
        let mut ops = Vec::new();
        while let Some(op) = match self.peek() {
            Token::Plus => Some(UnaryOp::Pos),
            Token::Minus => Some(UnaryOp::Neg),
            _ => None,
        } {
            self.next_tok();
            ops.push(op);
            if self.depth + ops.len() > self.max_depth {
                return Err(SheetError::LimitExceeded("formula nesting depth exceeded"));
            }
            self.bump()?;
        }
        let mut expr = self.parse_primary()?;
        let mut post = 0usize;
        while matches!(self.peek(), Token::Percent) {
            self.next_tok();
            post += 1;
            if self.depth + post > self.max_depth {
                return Err(SheetError::LimitExceeded("formula nesting depth exceeded"));
            }
            self.bump()?;
            expr = Expr::Unary {
                op: UnaryOp::Percent,
                expr: Box::new(expr),
            };
        }
        for op in ops.into_iter().rev() {
            expr = Expr::Unary {
                op,
                expr: Box::new(expr),
            };
        }
        Ok(expr)
    }

    fn parse_primary(&mut self) -> Result<Expr, SheetError> {
        self.bump()?;
        match self.next_tok() {
            Token::Number(n) => Ok(Expr::Number(n)),
            Token::Str(s) => Ok(Expr::Str(s)),
            Token::Bool(b) => Ok(Expr::Bool(b)),
            Token::Error(e) => Ok(Expr::Error(e)),
            Token::LParen => {
                let inner = self.parse_expr()?;
                if !matches!(self.next_tok(), Token::RParen) {
                    return Err(SheetError::Formula("expected ')' in formula"));
                }
                Ok(inner)
            }
            Token::QuotedSheet(sheet) => {
                if !matches!(self.next_tok(), Token::Bang) {
                    return Err(SheetError::Formula("expected '!' after quoted sheet name"));
                }
                self.parse_ref_after_sheet(Some(sheet))
            }
            Token::Ident(ident) => {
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
                match parse_cell_ref_token(&ident, None) {
                    Some(cref) => self.maybe_range(cref),
                    None => Ok(Expr::Error(String::from("#NAME?"))),
                }
            }
            _ => Err(SheetError::Formula("unexpected token in formula")),
        }
    }

    fn parse_ref_after_sheet(&mut self, sheet: Option<String>) -> Result<Expr, SheetError> {
        let ident = match self.next_tok() {
            Token::Ident(s) => s,
            Token::Error(e) => return Ok(Expr::Error(e)),
            _ => return Err(SheetError::Formula("expected cell reference after '!'")),
        };
        match parse_cell_ref_token(&ident, sheet) {
            Some(start) => self.maybe_range(start),
            None => Ok(Expr::Error(String::from("#REF!"))),
        }
    }

    fn maybe_range(&mut self, start: CellRef) -> Result<Expr, SheetError> {
        if !matches!(self.peek(), Token::Colon) {
            return Ok(Expr::Cell(start));
        }
        self.next_tok();
        let mut end_tok = self.next_tok();
        if matches!(end_tok, Token::QuotedSheet(_) | Token::Ident(_))
            && matches!(self.peek(), Token::Bang)
        {
            self.next_tok();
            end_tok = self.next_tok();
        }
        let Token::Ident(id) = end_tok else {
            return Ok(Expr::Error(String::from("#REF!")));
        };
        let Some(end) = parse_cell_ref_token(&id, start.sheet.clone()) else {
            return Ok(Expr::Error(String::from("#REF!")));
        };
        let sheet = start.sheet.clone();
        Ok(Expr::Range { sheet, start, end })
    }
}

/// Parses an Excel or ODS formula string into an [`Expr`] AST.
pub fn parse_formula(raw: &str, max_depth: usize) -> Result<Expr, SheetError> {
    let tokens = lex_formula(&normalize_formula(raw))?;
    let mut parser = Parser {
        tokens,
        pos: 0,
        depth: 0,
        max_depth: max_depth.max(4),
        nodes: 0,
    };
    let expr = parser.parse_expr()?;
    if !matches!(parser.peek(), Token::Eof) {
        return Err(SheetError::Formula("trailing tokens in formula"));
    }
    Ok(expr)
}

/// Shifts relative cell references inside an Excel formula by `(drow, dcol)`.
#[must_use]
pub(crate) fn shift_formula_refs(formula: &str, drow: i64, dcol: i64) -> String {
    if drow == 0 && dcol == 0 {
        return formula.to_string();
    }
    let (bytes, mut out, mut i) = (
        formula.as_bytes(),
        String::with_capacity(formula.len() + 8),
        0,
    );
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' || b == b'\'' {
            let start = i;
            let _ = scan_quoted(formula, &mut i, b, None);
            out.push_str(&formula[start..i]);
            continue;
        }
        if b.is_ascii_digit() || (b == b'.' && bytes.get(i + 1).is_some_and(u8::is_ascii_digit)) {
            let start = i;
            scan_number_literal(bytes, &mut i);
            out.push_str(&formula[start..i]);
            continue;
        }
        if b.is_ascii_alphabetic() || matches!(b, b'$' | b'_') {
            let start = i;
            take_while(bytes, &mut i, |c| {
                c.is_ascii_alphanumeric() || matches!(c, b'$' | b'_')
            });
            let tok = &formula[start..i];
            if !matches!(bytes.get(i), Some(b'(' | b'!'))
                && let Some(cref) = parse_cell_ref_token(tok, None)
            {
                let nc = i64::from(cref.col) + if cref.abs_col { 0 } else { dcol };
                let nr = i64::from(cref.row) + if cref.abs_row { 0 } else { drow };
                if !(0..16_384).contains(&nc) || !(0..1_048_576).contains(&nr) {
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

/// Rectangular sheet range shared across sparse evaluation, lookup, and interval DAG deps.
#[derive(Clone, Copy)]
struct Rect {
    si: usize,
    r0: u32,
    r1: u32,
    c0: u32,
    c1: u32,
}

impl Rect {
    #[inline]
    const fn contains(self, c: CellCoord) -> bool {
        c.row >= self.r0 && c.row <= self.r1 && c.col >= self.c0 && c.col <= self.c1
    }

    #[inline]
    const fn rows(self) -> u32 {
        self.r1 - self.r0 + 1
    }

    #[inline]
    const fn cols(self) -> u32 {
        self.c1 - self.c0 + 1
    }

    fn for_each(
        self,
        wb: &WorkbookData,
        mut f: impl FnMut(CellCoord, &CellValue) -> Result<(), CellValue>,
    ) -> Result<(), CellValue> {
        for (&c, cd) in wb.sheets[self.si]
            .cells
            .range(CellCoord::new(self.r0, self.c0)..=CellCoord::new(self.r1, self.c1))
        {
            if c.col >= self.c0 && c.col <= self.c1 {
                f(c, &cd.value)?;
            }
        }
        Ok(())
    }

    fn lookup_1d(
        self,
        wb: &WorkbookData,
        needle: &CellValue,
        match_type: i64,
    ) -> Result<u32, CellValue> {
        let is_vert = self.c0 == self.c1;
        let len = if is_vert { self.rows() } else { self.cols() } as usize;
        if len > MAX_LOOKUP_SCAN {
            return Err(err("#NUM!"));
        }
        let sh = &wb.sheets[self.si];
        let d1904 = wb.date_1904;
        let off = |c: CellCoord| {
            if is_vert {
                c.row - self.r0
            } else {
                c.col - self.c0
            }
        };
        if match_type == 0 {
            if compare_cell_values(&CellValue::Empty, needle, d1904) != Ordering::Equal {
                let mut found = None;
                let _ = self.for_each(wb, |c, v| {
                    if compare_cell_values(v, needle, d1904) == Ordering::Equal {
                        found = Some(off(c));
                        return Err(CellValue::Empty);
                    }
                    Ok(())
                });
                return found.ok_or_else(|| err("#N/A"));
            }
            for i in 0..len as u32 {
                let (r, c) = if is_vert {
                    (self.r0 + i, self.c0)
                } else {
                    (self.r0, self.c0 + i)
                };
                if compare_cell_values(sh.value_at(r, c), needle, d1904) == Ordering::Equal {
                    return Ok(i);
                }
            }
            return Err(err("#N/A"));
        }
        let stop = if match_type > 0 {
            Ordering::Greater
        } else {
            Ordering::Less
        };
        let mut best = None;
        let _ = self.for_each(wb, |c, v| {
            if same_lookup_type(v, needle) {
                if compare_cell_values(v, needle, d1904) != stop {
                    best = Some(off(c));
                } else {
                    return Err(CellValue::Empty);
                }
            }
            Ok(())
        });
        best.ok_or_else(|| err("#N/A"))
    }
}

#[derive(Clone, Copy)]
struct EvalCtx<'a> {
    wb: &'a WorkbookData,
    sheet: usize,
    depth: usize,
}

impl<'a> EvalCtx<'a> {
    #[inline]
    const fn d1904(self) -> bool {
        self.wb.date_1904
    }
    fn eval(self, e: &Expr) -> CellValue {
        eval_expr_ctx(e, self)
    }
    fn val(self, e: &Expr) -> Result<CellValue, CellValue> {
        let v = self.eval(e);
        if matches!(v, CellValue::Error(_)) {
            Err(v)
        } else {
            Ok(v)
        }
    }
    fn num(self, e: &Expr) -> Result<f64, CellValue> {
        to_number(&self.val(e)?, self.d1904()).ok_or_else(|| err("#VALUE!"))
    }
    fn bool(self, e: &Expr) -> Result<bool, CellValue> {
        to_bool(&self.val(e)?, self.d1904()).ok_or_else(|| err("#VALUE!"))
    }
    fn rect(self, sheet: Option<&str>, s: &CellRef, e: &CellRef) -> Result<Rect, CellValue> {
        let si = find_sheet_index(self.wb, sheet, self.sheet).ok_or_else(|| err("#REF!"))?;
        Ok(Rect {
            si,
            r0: s.row.min(e.row),
            r1: s.row.max(e.row),
            c0: s.col.min(e.col),
            c1: s.col.max(e.col),
        })
    }
}

#[inline]
fn err(code: &str) -> CellValue {
    CellValue::Error(String::from(code))
}

enum EvalFrame<'a> {
    Unary(UnaryOp),
    BinaryRhs { op: BinaryOp, rhs: &'a Expr },
    BinaryApply { op: BinaryOp, lhs: CellValue },
}

/// Evaluates a parsed formula [`Expr`] against `wb` in the context of sheet `sheet_idx`.
#[must_use]
pub fn eval_expr(expr: &Expr, wb: &WorkbookData, sheet_idx: usize) -> CellValue {
    eval_expr_ctx(
        expr,
        EvalCtx {
            wb,
            sheet: sheet_idx,
            depth: 0,
        },
    )
}

fn eval_expr_ctx(expr: &Expr, ctx: EvalCtx<'_>) -> CellValue {
    if ctx.depth > MAX_EVAL_CALL_DEPTH {
        return err("#VALUE!");
    }
    let (mut frames, mut cur) = (Vec::new(), expr);
    loop {
        let mut val = match cur {
            Expr::Unary { op, expr } => {
                frames.push(EvalFrame::Unary(*op));
                cur = expr;
                continue;
            }
            Expr::Binary { op, lhs, rhs } => {
                frames.push(EvalFrame::BinaryRhs { op: *op, rhs });
                cur = lhs;
                continue;
            }
            Expr::Number(n) => num_to_cell(*n),
            Expr::Str(s) => CellValue::Str(s.clone()),
            Expr::Bool(b) => CellValue::Bool(*b),
            Expr::Error(e) => CellValue::Error(e.clone()),
            Expr::Cell(cr) => find_sheet_index(ctx.wb, cr.sheet.as_deref(), ctx.sheet).map_or_else(
                || err("#REF!"),
                |si| ctx.wb.sheets[si].value_at(cr.row, cr.col).clone(),
            ),
            Expr::Range { .. } => err("#VALUE!"),
            Expr::Call { name, args } => eval_function(
                name,
                args,
                EvalCtx {
                    depth: ctx.depth + 1,
                    ..ctx
                },
            )
            .unwrap_or_else(|e| e),
        };
        loop {
            match frames.pop() {
                None => return val,
                Some(EvalFrame::Unary(op)) if !matches!(val, CellValue::Error(_)) => {
                    val = to_number(&val, ctx.d1904()).map_or_else(
                        || err("#VALUE!"),
                        |n| {
                            num_to_cell(match op {
                                UnaryOp::Pos => n,
                                UnaryOp::Neg => -n,
                                UnaryOp::Percent => n / 100.0,
                            })
                        },
                    );
                }
                Some(EvalFrame::BinaryRhs { op, rhs }) if !matches!(val, CellValue::Error(_)) => {
                    frames.push(EvalFrame::BinaryApply { op, lhs: val });
                    cur = rhs;
                    break;
                }
                Some(EvalFrame::BinaryApply { op, lhs }) if !matches!(val, CellValue::Error(_)) => {
                    val = eval_binary(op, &lhs, &val, ctx.d1904());
                }
                _ => {}
            }
        }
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

fn num_to_cell(n: f64) -> CellValue {
    if !n.is_finite() {
        return err("#NUM!");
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

fn to_number(v: &CellValue, d1904: bool) -> Option<f64> {
    match v {
        CellValue::Empty => Some(0.0),
        CellValue::Bool(b) => Some(f64::from(u8::from(*b))),
        CellValue::Str(s) => s.trim().parse::<f64>().ok().filter(|f| f.is_finite()),
        other => to_number_strict(other, d1904),
    }
}

fn to_number_strict(v: &CellValue, d1904: bool) -> Option<f64> {
    match v {
        CellValue::Int(i) => Some(*i as f64),
        CellValue::Float(f) => f.is_finite().then_some(*f),
        CellValue::Date(d) => Some(date32_to_excel_serial(*d, d1904)),
        CellValue::Timestamp(us) => Some(timestamp_us_to_excel_serial(*us, d1904)),
        _ => None,
    }
}

fn to_bool(v: &CellValue, d1904: bool) -> Option<bool> {
    match v {
        CellValue::Empty => Some(false),
        CellValue::Bool(b) => Some(*b),
        CellValue::Str(s) if s.eq_ignore_ascii_case("TRUE") => Some(true),
        CellValue::Str(s) if s.eq_ignore_ascii_case("FALSE") => Some(false),
        other => to_number_strict(other, d1904).map(|n| n != 0.0),
    }
}

fn to_text(v: &CellValue) -> String {
    match v {
        CellValue::Empty => String::new(),
        CellValue::Bool(b) => String::from(if *b { "TRUE" } else { "FALSE" }),
        CellValue::Int(i) => format!("{i}"),
        CellValue::Float(f) => format!("{f}"),
        CellValue::Str(s) | CellValue::Error(s) => s.clone(),
        CellValue::Date(d) => format_date32_iso(*d),
        CellValue::Timestamp(us) => format_timestamp_us_iso(*us),
    }
}

#[inline]
const fn apply_ord(op: BinaryOp, ord: Ordering) -> bool {
    match op {
        BinaryOp::Eq => matches!(ord, Ordering::Equal),
        BinaryOp::Ne => !matches!(ord, Ordering::Equal),
        BinaryOp::Lt => matches!(ord, Ordering::Less),
        BinaryOp::Le => !matches!(ord, Ordering::Greater),
        BinaryOp::Gt => matches!(ord, Ordering::Greater),
        BinaryOp::Ge => !matches!(ord, Ordering::Less),
        _ => false,
    }
}

fn eval_binary(op: BinaryOp, lv: &CellValue, rv: &CellValue, d1904: bool) -> CellValue {
    match op {
        BinaryOp::Concat => {
            let (l, r) = (to_text(lv), to_text(rv));
            if l.len().saturating_add(r.len()) > MAX_FORMULA_STR_BYTES {
                return err("#VALUE!");
            }
            let mut out = String::with_capacity(l.len() + r.len());
            out.push_str(&l);
            out.push_str(&r);
            CellValue::Str(out)
        }
        BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div | BinaryOp::Pow => {
            let (Some(a), Some(b)) = (to_number(lv, d1904), to_number(rv, d1904)) else {
                return err("#VALUE!");
            };
            match op {
                BinaryOp::Add => num_to_cell(a + b),
                BinaryOp::Sub => num_to_cell(a - b),
                BinaryOp::Mul => num_to_cell(a * b),
                BinaryOp::Div => {
                    if b == 0.0 {
                        err("#DIV/0!")
                    } else {
                        num_to_cell(a / b)
                    }
                }
                BinaryOp::Pow => f64_pow(a, b)
                    .map(num_to_cell)
                    .unwrap_or_else(|| err("#NUM!")),
                _ => unreachable!(),
            }
        }
        _ => CellValue::Bool(apply_ord(op, compare_cell_values(lv, rv, d1904))),
    }
}

fn compare_cell_values(a: &CellValue, b: &CellValue, d1904: bool) -> Ordering {
    match (a, b) {
        (CellValue::Empty, CellValue::Empty) => Ordering::Equal,
        (CellValue::Empty, CellValue::Str(s)) => "".cmp(s.as_str()),
        (CellValue::Str(s), CellValue::Empty) => s.as_str().cmp(""),
        (CellValue::Empty, CellValue::Bool(bv)) => false.cmp(bv),
        (CellValue::Bool(av), CellValue::Empty) => av.cmp(&false),
        (CellValue::Str(sa), CellValue::Str(sb)) => cmp_ascii_ci(sa, sb),
        (CellValue::Bool(ba), CellValue::Bool(bb)) => ba.cmp(bb),
        _ => {
            let num = |v: &CellValue| {
                if matches!(v, CellValue::Empty) {
                    Some(0.0)
                } else {
                    to_number_strict(v, d1904)
                }
            };
            if let (Some(na), Some(nb)) = (num(a), num(b)) {
                return na.partial_cmp(&nb).unwrap_or(Ordering::Equal);
            }
            type_rank(a).cmp(&type_rank(b))
        }
    }
}

const fn type_rank(v: &CellValue) -> u8 {
    match v {
        CellValue::Str(_) => 1,
        CellValue::Bool(_) => 2,
        CellValue::Error(_) => 3,
        _ => 0,
    }
}

fn same_lookup_type(a: &CellValue, b: &CellValue) -> bool {
    !matches!(a, CellValue::Empty | CellValue::Error(_))
        && !matches!(b, CellValue::Empty | CellValue::Error(_))
        && type_rank(a) == type_rank(b)
}

fn cmp_ascii_ci(a: &str, b: &str) -> Ordering {
    for (ca, cb) in a.chars().zip(b.chars()) {
        let ord = ca.to_ascii_lowercase().cmp(&cb.to_ascii_lowercase());
        if ord != Ordering::Equal {
            return ord;
        }
    }
    a.len().cmp(&b.len())
}

fn visit_args(
    args: &[Expr],
    ctx: EvalCtx<'_>,
    prop_err: bool,
    mut f: impl FnMut(&CellValue, bool) -> Result<(), CellValue>,
) -> Result<(), CellValue> {
    for arg in args {
        match arg {
            Expr::Range { sheet, start, end } => {
                ctx.rect(sheet.as_deref(), start, end)?
                    .for_each(ctx.wb, |_, v| {
                        if prop_err && matches!(v, CellValue::Error(_)) {
                            return Err(v.clone());
                        }
                        f(v, true)
                    })?;
            }
            _ => {
                let v = ctx.eval(arg);
                if prop_err && matches!(v, CellValue::Error(_)) {
                    return Err(v);
                }
                f(&v, false)?;
            }
        }
    }
    Ok(())
}

fn visit_numeric_args(
    args: &[Expr],
    ctx: EvalCtx<'_>,
    mut f: impl FnMut(f64),
) -> Result<(), CellValue> {
    visit_args(args, ctx, true, |v, from_range| {
        let n = if from_range {
            to_number_strict(v, ctx.d1904())
        } else {
            Some(to_number(v, ctx.d1904()).ok_or_else(|| err("#VALUE!"))?)
        };
        if let Some(x) = n {
            f(x);
        }
        Ok(())
    })
}

fn eval_function(name: &str, args: &[Expr], ctx: EvalCtx<'_>) -> Result<CellValue, CellValue> {
    let arity = |lo, hi| {
        if (lo..=hi).contains(&args.len()) {
            Ok(())
        } else {
            Err(err("#VALUE!"))
        }
    };
    let unary = || -> Result<CellValue, CellValue> {
        arity(1, 1)?;
        ctx.val(&args[0])
    };
    match name {
        "SUM" | "AVERAGE" | "AVG" | "MIN" | "MAX" => {
            let (mut acc, mut cnt, mut best) = (0.0, 0u64, None::<f64>);
            let is_min = name == "MIN";
            visit_numeric_args(args, ctx, |x| {
                acc += x;
                cnt += 1;
                best = Some(best.map_or(x, |b| if is_min { b.min(x) } else { b.max(x) }));
            })?;
            match name {
                "SUM" => Ok(num_to_cell(acc)),
                "MIN" | "MAX" => Ok(num_to_cell(best.unwrap_or(0.0))),
                _ if cnt == 0 => Err(err("#DIV/0!")),
                _ => Ok(num_to_cell(acc / (cnt as f64))),
            }
        }
        "COUNT" | "COUNTA" => {
            let mut cnt = 0i64;
            let all = name == "COUNTA";
            let _ = visit_args(args, ctx, false, |v, from_range| {
                let ok = if all {
                    !matches!(v, CellValue::Empty)
                } else if from_range {
                    to_number_strict(v, ctx.d1904()).is_some()
                } else {
                    !matches!(v, CellValue::Empty | CellValue::Error(_))
                        && to_number(v, ctx.d1904()).is_some()
                };
                cnt += i64::from(ok);
                Ok(())
            });
            Ok(CellValue::Int(cnt))
        }
        "IF" => {
            arity(2, 3)?;
            if ctx.bool(&args[0])? {
                Ok(ctx.eval(&args[1]))
            } else {
                Ok(args.get(2).map_or(CellValue::Bool(false), |e| ctx.eval(e)))
            }
        }
        "IFS" => {
            if args.is_empty() || !args.len().is_multiple_of(2) {
                return Err(err("#VALUE!"));
            }
            for p in args.chunks_exact(2) {
                if ctx.bool(&p[0])? {
                    return Ok(ctx.eval(&p[1]));
                }
            }
            Err(err("#N/A"))
        }
        "IFERROR" => {
            arity(2, 2)?;
            let v = ctx.eval(&args[0]);
            Ok(if matches!(v, CellValue::Error(_)) {
                ctx.eval(&args[1])
            } else {
                v
            })
        }
        "AND" | "OR" => {
            let is_and = name == "AND";
            let (mut saw, mut acc) = (false, is_and);
            visit_args(args, ctx, true, |v, from_range| {
                let b = if from_range {
                    match v {
                        CellValue::Bool(b) => Some(*b),
                        CellValue::Int(i) => Some(*i != 0),
                        CellValue::Float(f) => f.is_finite().then_some(*f != 0.0),
                        _ => None,
                    }
                } else {
                    Some(to_bool(v, ctx.d1904()).ok_or_else(|| err("#VALUE!"))?)
                };
                if let Some(bv) = b {
                    saw = true;
                    acc = if is_and { acc && bv } else { acc || bv };
                }
                Ok(())
            })?;
            if saw {
                Ok(CellValue::Bool(acc))
            } else {
                Err(err("#VALUE!"))
            }
        }
        "NOT" => to_bool(&unary()?, ctx.d1904())
            .map(|b| CellValue::Bool(!b))
            .ok_or_else(|| err("#VALUE!")),
        "ABS" => to_number(&unary()?, ctx.d1904())
            .map(|n| num_to_cell(n.abs()))
            .ok_or_else(|| err("#VALUE!")),
        "LEN" => Ok(CellValue::Int(to_text(&unary()?).chars().count() as i64)),
        "UPPER" => Ok(CellValue::Str(to_text(&unary()?).to_uppercase())),
        "LOWER" => Ok(CellValue::Str(to_text(&unary()?).to_lowercase())),
        "TRIM" => {
            let mut out = String::new();
            for word in to_text(&unary()?).split(' ') {
                if !word.is_empty() {
                    if !out.is_empty() {
                        out.push(' ');
                    }
                    out.push_str(word);
                }
            }
            Ok(CellValue::Str(out))
        }
        "ROUND" => {
            arity(2, 2)?;
            let (x, dt) = (ctx.num(&args[0])?, f64_trunc(ctx.num(&args[1])?));
            if dt > 308.0 {
                return Ok(num_to_cell(x));
            }
            if dt < -308.0 {
                return Ok(CellValue::Int(0));
            }
            let d = dt as i32;
            let f = pow10_f64(d);
            let out = if d >= 0 {
                let s = x * f;
                if s.is_finite() { f64_round(s) / f } else { x }
            } else {
                f64_round(x / f) * f
            };
            Ok(num_to_cell(out))
        }
        "FLOOR" | "CEILING" => {
            arity(1, 2)?;
            let is_floor = name == "FLOOR";
            let x = ctx.num(&args[0])?;
            let sig = args.get(1).map_or(Ok(1.0), |e| ctx.num(e))?;
            if sig == 0.0 {
                return if is_floor {
                    Err(err("#DIV/0!"))
                } else {
                    Ok(CellValue::Int(0))
                };
            }
            if x > 0.0 && sig < 0.0 {
                return Err(err("#NUM!"));
            }
            let q = x / sig;
            Ok(num_to_cell(
                (if is_floor { f64_floor(q) } else { f64_ceil(q) }) * sig,
            ))
        }
        "LEFT" | "RIGHT" => {
            arity(1, 2)?;
            let s = to_text(&ctx.val(&args[0])?);
            let nf = args.get(1).map_or(Ok(1.0), |e| ctx.num(e))?;
            if nf < 0.0 {
                return Err(err("#VALUE!"));
            }
            let n = f64_to_usize_sat(nf);
            Ok(CellValue::Str(if name == "LEFT" {
                s.chars().take(n).collect()
            } else {
                s.chars()
                    .skip(s.chars().count().saturating_sub(n))
                    .collect()
            }))
        }
        "MID" => {
            arity(3, 3)?;
            let s = to_text(&ctx.val(&args[0])?);
            let (st, ln) = (f64_trunc(ctx.num(&args[1])?), f64_trunc(ctx.num(&args[2])?));
            if st < 1.0 || ln < 0.0 {
                return Err(err("#VALUE!"));
            }
            Ok(CellValue::Str(
                s.chars()
                    .skip(f64_to_usize_sat(st - 1.0))
                    .take(f64_to_usize_sat(ln))
                    .collect(),
            ))
        }
        "CONCAT" | "CONCATENATE" => {
            let mut out = String::new();
            visit_args(args, ctx, true, |v, _| {
                let s = to_text(v);
                if out.len().saturating_add(s.len()) > MAX_FORMULA_STR_BYTES {
                    return Err(err("#VALUE!"));
                }
                out.push_str(&s);
                Ok(())
            })?;
            Ok(CellValue::Str(out))
        }
        "VLOOKUP" => eval_vlookup(args, ctx),
        "INDEX" => eval_index(args, ctx),
        "MATCH" => eval_match(args, ctx),
        "SUMIF" => eval_sumif(args, ctx),
        "COUNTIF" => eval_countif(args, ctx),
        _ => Err(err("#NAME?")),
    }
}

#[inline]
fn f64_to_usize_sat(v: f64) -> usize {
    let t = f64_trunc(v);
    if t >= (usize::MAX as f64) {
        usize::MAX
    } else {
        t as usize
    }
}

fn match_scalar(v: &CellValue, needle: &CellValue, mt: i64, d1904: bool) -> bool {
    if mt == 0 {
        compare_cell_values(v, needle, d1904) == Ordering::Equal
    } else {
        let stop = if mt > 0 {
            Ordering::Greater
        } else {
            Ordering::Less
        };
        same_lookup_type(v, needle) && compare_cell_values(v, needle, d1904) != stop
    }
}

fn eval_vlookup(args: &[Expr], ctx: EvalCtx<'_>) -> Result<CellValue, CellValue> {
    if !(3..=4).contains(&args.len()) {
        return Err(err("#VALUE!"));
    }
    let (needle, col_t) = (ctx.val(&args[0])?, f64_trunc(ctx.num(&args[2])?));
    if !col_t.is_finite() || col_t < 1.0 {
        return Err(err("#VALUE!"));
    }
    let mt = i64::from(args.get(3).map_or(Ok(true), |e| ctx.bool(e))?);
    match &args[1] {
        Expr::Range { sheet, start, end } => {
            let r = ctx.rect(sheet.as_deref(), start, end)?;
            if !(1.0..=f64::from(r.cols())).contains(&col_t) {
                return Err(err("#REF!"));
            }
            let col = (col_t as u32)
                .checked_sub(1)
                .and_then(|off| r.c0.checked_add(off))
                .ok_or_else(|| err("#REF!"))?;
            let ro = Rect { c1: r.c0, ..r }.lookup_1d(ctx.wb, &needle, mt)?;
            let row = r.r0.checked_add(ro).ok_or_else(|| err("#REF!"))?;
            Ok(ctx.wb.sheets[r.si].value_at(row, col).clone())
        }
        other => {
            if !(1.0..=1.0).contains(&col_t) {
                return Err(err("#REF!"));
            }
            let v = ctx.eval(other);
            match_scalar(&v, &needle, mt, ctx.d1904())
                .then_some(v)
                .ok_or_else(|| err("#N/A"))
        }
    }
}

fn eval_index(args: &[Expr], ctx: EvalCtx<'_>) -> Result<CellValue, CellValue> {
    if !(2..=3).contains(&args.len()) {
        return Err(err("#VALUE!"));
    }
    let row_t = f64_trunc(ctx.num(&args[1])?);
    let col_t = args.get(2).map(|e| ctx.num(e).map(f64_trunc)).transpose()?;
    match &args[0] {
        Expr::Range { sheet, start, end } => {
            let rect = ctx.rect(sheet.as_deref(), start, end)?;
            let (r, c) = match col_t {
                Some(ct) => (row_t, ct),
                None if rect.r0 == rect.r1 => (1.0, row_t),
                None => (row_t, 1.0),
            };
            if !(1.0..=f64::from(rect.rows())).contains(&r)
                || !(1.0..=f64::from(rect.cols())).contains(&c)
            {
                return Err(err("#REF!"));
            }
            let row = (r as u32)
                .checked_sub(1)
                .and_then(|off| rect.r0.checked_add(off))
                .ok_or_else(|| err("#REF!"))?;
            let col = (c as u32)
                .checked_sub(1)
                .and_then(|off| rect.c0.checked_add(off))
                .ok_or_else(|| err("#REF!"))?;
            Ok(ctx.wb.sheets[rect.si].value_at(row, col).clone())
        }
        other => {
            let v = ctx.eval(other);
            (row_t == 1.0 && col_t.unwrap_or(1.0) == 1.0)
                .then_some(v)
                .ok_or_else(|| err("#REF!"))
        }
    }
}

fn eval_match(args: &[Expr], ctx: EvalCtx<'_>) -> Result<CellValue, CellValue> {
    if !(2..=3).contains(&args.len()) {
        return Err(err("#VALUE!"));
    }
    let needle = ctx.val(&args[0])?;
    let mt = args
        .get(2)
        .map_or(Ok(1), |e| ctx.num(e).map(|n| f64_trunc(n) as i64))?;
    match &args[1] {
        Expr::Range { sheet, start, end } => {
            let r = ctx.rect(sheet.as_deref(), start, end)?;
            if r.r1 > r.r0 && r.c1 > r.c0 {
                return Err(err("#N/A"));
            }
            Ok(CellValue::Int(
                i64::from(r.lookup_1d(ctx.wb, &needle, mt)?) + 1,
            ))
        }
        other => match_scalar(&ctx.eval(other), &needle, mt, ctx.d1904())
            .then_some(CellValue::Int(1))
            .ok_or_else(|| err("#N/A")),
    }
}

fn wildcard_match_ci(pattern: &str, text: &str) -> bool {
    let (mut pat, mut chars) = (Vec::<(u8, char)>::new(), pattern.chars());
    while let Some(c) = chars.next() {
        match c {
            '~' => pat.push((0, chars.next().unwrap_or('~').to_ascii_lowercase())),
            '*' if pat.last().map(|t| t.0) != Some(2) => pat.push((2, '*')),
            '*' => {}
            '?' => pat.push((1, '?')),
            _ => pat.push((0, c.to_ascii_lowercase())),
        }
    }
    let txt: Vec<char> = text.chars().map(|c| c.to_ascii_lowercase()).collect();
    let (mut pi, mut ti, mut star) = (0, 0, None::<(usize, usize)>);
    while ti < txt.len() {
        match pat.get(pi) {
            Some(&(2, _)) => {
                star = Some((pi, ti));
                pi += 1;
            }
            Some(&(1, _)) => {
                pi += 1;
                ti += 1;
            }
            Some(&(0, ch)) if ch == txt[ti] => {
                pi += 1;
                ti += 1;
            }
            _ => {
                let Some((sp, st)) = star else {
                    return false;
                };
                star = Some((sp, st + 1));
                ti = st + 1;
                pi = sp + 1;
            }
        }
    }
    while matches!(pat.get(pi), Some(&(2, _))) {
        pi += 1;
    }
    pi == pat.len()
}

fn matches_criteria(val: &CellValue, crit: &CellValue, d1904: bool) -> bool {
    let eq_num = |v: &CellValue, n: f64| {
        to_number_strict(v, d1904) == Some(n)
            || matches!(v, CellValue::Str(t) if t.trim().parse::<f64>().ok() == Some(n))
    };
    if let CellValue::Str(s) = crit {
        let (op, rhs) = [
            (">=", BinaryOp::Ge),
            ("<=", BinaryOp::Le),
            ("<>", BinaryOp::Ne),
            (">", BinaryOp::Gt),
            ("<", BinaryOp::Lt),
            ("=", BinaryOp::Eq),
        ]
        .into_iter()
        .find_map(|(pfx, o)| s.strip_prefix(pfx).map(|r| (o, r)))
        .unwrap_or((BinaryOp::Eq, s.as_str()));

        if matches!(
            op,
            BinaryOp::Gt | BinaryOp::Ge | BinaryOp::Lt | BinaryOp::Le
        ) {
            if let Ok(num) = rhs.trim().parse::<f64>()
                && num.is_finite()
            {
                return to_number_strict(val, d1904)
                    .and_then(|vn| vn.partial_cmp(&num))
                    .is_some_and(|o| apply_ord(op, o));
            }
            return matches!(val, CellValue::Str(vs) if apply_ord(op, cmp_ascii_ci(vs, rhs)));
        }
        let eq = if rhs.is_empty() {
            matches!(val, CellValue::Empty)
                || (op != BinaryOp::Ne && matches!(val, CellValue::Str(t) if t.is_empty()))
        } else if !rhs.contains(['*', '?', '~'])
            && let Ok(n) = rhs.trim().parse::<f64>()
            && n.is_finite()
        {
            eq_num(val, n)
        } else if rhs.eq_ignore_ascii_case("TRUE") || rhs.eq_ignore_ascii_case("FALSE") {
            let want = rhs.eq_ignore_ascii_case("TRUE");
            matches!(val, CellValue::Bool(b) if *b == want)
                || matches!(val, CellValue::Str(t) if t.eq_ignore_ascii_case(rhs))
        } else {
            matches!(val, CellValue::Str(vs) if wildcard_match_ci(rhs, vs))
        };
        return if op == BinaryOp::Ne { !eq } else { eq };
    }
    match crit {
        CellValue::Empty => {
            matches!(val, CellValue::Empty) || to_number_strict(val, d1904) == Some(0.0)
        }
        CellValue::Bool(cb) => matches!(val, CellValue::Bool(vb) if vb == cb),
        CellValue::Error(ce) => matches!(val, CellValue::Error(ve) if ve.eq_ignore_ascii_case(ce)),
        _ => to_number_strict(crit, d1904).is_some_and(|cn| eq_num(val, cn)),
    }
}

fn eval_countif(args: &[Expr], ctx: EvalCtx<'_>) -> Result<CellValue, CellValue> {
    if args.len() != 2 {
        return Err(err("#VALUE!"));
    }
    let crit = ctx.val(&args[1])?;
    let Expr::Range { sheet, start, end } = &args[0] else {
        return Ok(CellValue::Int(i64::from(matches_criteria(
            &ctx.eval(&args[0]),
            &crit,
            ctx.d1904(),
        ))));
    };
    let r = ctx.rect(sheet.as_deref(), start, end)?;
    let empty_hit = matches_criteria(&CellValue::Empty, &crit, ctx.d1904());
    let mut cnt = 0u64;
    let _ = r.for_each(ctx.wb, |_, v| {
        cnt += u64::from(matches_criteria(v, &crit, ctx.d1904()) != empty_hit);
        Ok(())
    });
    let res = if empty_hit {
        u64::from(r.rows())
            .saturating_mul(u64::from(r.cols()))
            .saturating_sub(cnt)
    } else {
        cnt
    };
    Ok(CellValue::Int(res as i64))
}

fn eval_sumif(args: &[Expr], ctx: EvalCtx<'_>) -> Result<CellValue, CellValue> {
    if !(2..=3).contains(&args.len()) {
        return Err(err("#VALUE!"));
    }
    let crit = ctx.val(&args[1])?;
    let Expr::Range { sheet, start, end } = &args[0] else {
        let cv = ctx.eval(&args[0]);
        let sv = args.get(2).map_or_else(|| cv.clone(), |e| ctx.eval(e));
        let n = if matches_criteria(&cv, &crit, ctx.d1904()) {
            to_number_strict(&sv, ctx.d1904()).unwrap_or(0.0)
        } else {
            0.0
        };
        return Ok(num_to_cell(n));
    };
    let cr = ctx.rect(sheet.as_deref(), start, end)?;
    let (ssi, sr0, sc0) = match args.get(2) {
        None => (cr.si, cr.r0, cr.c0),
        Some(Expr::Range { sheet, start, end }) => {
            let sr = ctx.rect(sheet.as_deref(), start, end)?;
            (sr.si, sr.r0, sr.c0)
        }
        Some(Expr::Cell(c)) => (
            find_sheet_index(ctx.wb, c.sheet.as_deref(), ctx.sheet).ok_or_else(|| err("#REF!"))?,
            c.row,
            c.col,
        ),
        Some(_) => return Err(err("#VALUE!")),
    };
    let mut acc = 0.0;
    if args.len() == 2 || !matches_criteria(&CellValue::Empty, &crit, ctx.d1904()) {
        let _ = cr.for_each(ctx.wb, |c, cv| {
            if matches_criteria(cv, &crit, ctx.d1904()) {
                let sv = if args.len() == 2 {
                    cv
                } else if let (Some(r), Some(col)) = (
                    sr0.checked_add(c.row - cr.r0),
                    sc0.checked_add(c.col - cr.c0),
                ) {
                    ctx.wb.sheets[ssi].value_at(r, col)
                } else {
                    &CellValue::Empty
                };
                acc += to_number_strict(sv, ctx.d1904()).unwrap_or(0.0);
            }
            Ok(())
        });
    } else {
        let sr = Rect {
            si: ssi,
            r0: sr0,
            r1: sr0.saturating_add(cr.r1 - cr.r0),
            c0: sc0,
            c1: sc0.saturating_add(cr.c1 - cr.c0),
        };
        let _ = sr.for_each(ctx.wb, |c, sv| {
            if let Some(n) = to_number_strict(sv, ctx.d1904())
                && let (Some(r), Some(col)) = (
                    cr.r0.checked_add(c.row - sr0),
                    cr.c0.checked_add(c.col - sc0),
                )
                && matches_criteria(ctx.wb.sheets[cr.si].value_at(r, col), &crit, ctx.d1904())
            {
                acc += n;
            }
            Ok(())
        });
    }
    Ok(num_to_cell(acc))
}

fn pow10_f64(exp: i32) -> f64 {
    let (mut acc, mut base, mut e) = (1.0, 10.0, exp.unsigned_abs());
    while e > 0 {
        if (e & 1) != 0 {
            acc *= base;
        }
        base *= base;
        e >>= 1;
    }
    acc
}

fn ldexp_f64(val: f64, k: i32) -> f64 {
    let p2 = |e: i32| f64::from_bits(((1023 + e) as u64) << 52);
    if k < -1022 {
        if k < -2044 {
            0.0
        } else {
            (val * p2(k + 1022)) * p2(-1022)
        }
    } else if k > 1023 {
        if k > 2046 {
            if val < 0.0 {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            }
        } else {
            (val * p2(k - 1023)) * p2(1023)
        }
    } else {
        val * p2(k)
    }
}

fn f64_pow(base: f64, exp: f64) -> Option<f64> {
    if !base.is_finite() || !exp.is_finite() {
        return None;
    }
    if exp == 0.0 {
        return Some(1.0);
    }
    if base == 0.0 {
        return (exp > 0.0).then_some(0.0);
    }
    if f64_trunc(exp) == exp && exp.abs() <= 1_000_000.0 {
        let (mut e, mut acc, mut b) = (exp.abs() as u64, 1.0, base);
        let odd = (e & 1) != 0;
        while e > 0 {
            if (e & 1) != 0 {
                acc *= b;
            }
            b *= b;
            e >>= 1;
        }
        if exp > 0.0 {
            return acc.is_finite().then_some(acc);
        }
        if acc.is_finite() && acc != 0.0 {
            return (1.0 / acc).is_finite().then_some(1.0 / acc);
        }
        let mag = f64_exp(exp * f64_ln(base.abs())?);
        let signed = if base < 0.0 && odd { -mag } else { mag };
        return signed.is_finite().then_some(signed);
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
    let (bits, adj) = if ((x.to_bits() >> 52) & 0x7FF) == 0 {
        ((x * f64::from_bits((1023 + 54) << 52)).to_bits(), 54)
    } else {
        (x.to_bits(), 0)
    };
    let exp = (((bits >> 52) & 0x7FF) as i32) - 1023 - adj;
    let mant = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | (1023u64 << 52));
    let t = (mant - 1.0) / (mant + 1.0);
    let (t2, mut term, mut sum) = (t * t, t, 0.0);
    for k in 0..16u32 {
        sum += term / f64::from(2 * k + 1);
        term *= t2;
    }
    Some(2.0 * sum + f64::from(exp) * core::f64::consts::LN_2)
}

fn f64_exp(x: f64) -> f64 {
    if x > 709.782_712_893_384 {
        return f64::INFINITY;
    }
    if x < -745.133_219_101_941_2 {
        return 0.0;
    }
    let k = f64_round(x / core::f64::consts::LN_2) as i32;
    let r = x - f64::from(k) * core::f64::consts::LN_2;
    let (mut term, mut sum) = (1.0, 1.0);
    for n in 1..22u32 {
        term *= r / f64::from(n);
        sum += term;
    }
    ldexp_f64(sum, k)
}

fn collect_expr_deps(
    expr: &Expr,
    wb: &WorkbookData,
    cur_sheet: usize,
    pts: &mut BTreeSet<(usize, CellCoord)>,
    rngs: &mut Vec<Rect>,
) {
    let mut stack = alloc::vec![expr];
    while let Some(node) = stack.pop() {
        match node {
            Expr::Cell(cr) => {
                if let Some(si) = find_sheet_index(wb, cr.sheet.as_deref(), cur_sheet) {
                    pts.insert((si, CellCoord::new(cr.row, cr.col)));
                }
            }
            Expr::Range { sheet, start, end } => {
                if let Some(si) = find_sheet_index(wb, sheet.as_deref(), cur_sheet) {
                    rngs.push(Rect {
                        si,
                        r0: start.row.min(end.row),
                        r1: start.row.max(end.row),
                        c0: start.col.min(end.col),
                        c1: start.col.max(end.col),
                    });
                }
            }
            Expr::Unary { expr, .. } => stack.push(expr),
            Expr::Binary { lhs, rhs, .. } => {
                stack.push(lhs);
                stack.push(rhs);
            }
            Expr::Call { args, .. } => stack.extend(args.iter()),
            _ => {}
        }
    }
}

/// Performs dependency-DAG topological recalculation over all formula cells (when `dirty == None`)
/// or only over `dirty` cells and their transitive dependents (when `dirty == Some(...)`).
pub fn recalculate_workbook(
    wb: &mut WorkbookData,
    dirty: Option<&[(usize, CellCoord)]>,
    limits: &SheetLimits,
) -> Result<RecalcReport, SheetError> {
    type NodeKey = (usize, CellCoord);
    type NodeInfo = (Option<Expr>, BTreeSet<NodeKey>, Vec<Rect>);

    let mut nodes: BTreeMap<NodeKey, NodeInfo> = BTreeMap::new();
    let mut rev_point: BTreeMap<NodeKey, Vec<NodeKey>> = BTreeMap::new();
    let mut rev_ranges: BTreeMap<usize, Vec<(Rect, NodeKey)>> = BTreeMap::new();

    for (si, sheet) in wb.sheets.iter().enumerate() {
        for (&coord, cell) in &sheet.cells {
            let Some(ref ftext) = cell.formula else {
                continue;
            };
            let key = (si, coord);
            let (mut pts, mut rngs) = (BTreeSet::new(), Vec::new());
            let ast = parse_formula(ftext, limits.max_formula_depth).ok();
            if let Some(ref expr) = ast {
                collect_expr_deps(expr, wb, si, &mut pts, &mut rngs);
                for &d in &pts {
                    rev_point.entry(d).or_default().push(key);
                }
                for &rd in &rngs {
                    rev_ranges.entry(rd.si).or_default().push((rd, key));
                }
            }
            nodes.insert(key, (ast, pts, rngs));
        }
    }
    if nodes.is_empty() {
        return Ok(RecalcReport::default());
    }

    let target: BTreeSet<NodeKey> = match dirty {
        None => nodes.keys().copied().collect(),
        Some(seeds) => {
            let (mut vis, mut q) = (BTreeSet::new(), VecDeque::new());
            for &s in seeds {
                if vis.insert(s) {
                    q.push_back(s);
                }
            }
            while let Some(cur) = q.pop_front() {
                for &d in rev_point.get(&cur).into_iter().flatten() {
                    if vis.insert(d) {
                        q.push_back(d);
                    }
                }
                for &(rd, d) in rev_ranges.get(&cur.0).into_iter().flatten() {
                    if rd.contains(cur.1) && vis.insert(d) {
                        q.push_back(d);
                    }
                }
            }
            vis.into_iter().filter(|k| nodes.contains_key(k)).collect()
        }
    };
    if target.is_empty() {
        return Ok(RecalcReport::default());
    }

    let (mut in_deg, mut sub_rev, mut edges) = (
        BTreeMap::new(),
        BTreeMap::<NodeKey, Vec<NodeKey>>::new(),
        0usize,
    );
    for &node in &target {
        let (mut deg, mut seen) = (0usize, BTreeSet::new());
        let mut add = |d: NodeKey| -> Result<(), SheetError> {
            if seen.insert(d) {
                deg += 1;
                edges += 1;
                if edges > MAX_DAG_EDGES {
                    return Err(SheetError::LimitExceeded(
                        "formula dependency graph edge limit exceeded",
                    ));
                }
                sub_rev.entry(d).or_default().push(node);
            }
            Ok(())
        };
        let (_, pts, rngs) = &nodes[&node];
        for &d in pts {
            if target.contains(&d) {
                add(d)?;
            }
        }
        for &rd in rngs {
            for &d in target.range(
                (rd.si, CellCoord::new(rd.r0, rd.c0))..=(rd.si, CellCoord::new(rd.r1, rd.c1)),
            ) {
                if rd.contains(d.1) {
                    add(d)?;
                }
            }
        }
        in_deg.insert(node, deg);
    }

    let (mut ready, mut report, mut evaluated) = (
        in_deg
            .iter()
            .filter(|&(_, &d)| d == 0)
            .map(|(&k, _)| k)
            .collect::<VecDeque<_>>(),
        RecalcReport::default(),
        BTreeSet::new(),
    );
    while let Some(node) = ready.pop_front() {
        evaluated.insert(node);
        let new_val = nodes[&node]
            .0
            .as_ref()
            .map_or_else(|| err("#VALUE!"), |a| eval_expr(a, wb, node.0));
        wb.sheets[node.0]
            .cells
            .entry(node.1)
            .and_modify(|c| c.value = new_val.clone())
            .or_insert_with(|| CellData::value(new_val));
        report.updated.push(node);
        for &nxt in sub_rev.get(&node).into_iter().flatten() {
            if let Some(d) = in_deg.get_mut(&nxt) {
                *d = d.saturating_sub(1);
                if *d == 0 {
                    ready.push_back(nxt);
                }
            }
        }
    }
    for &node in target.difference(&evaluated) {
        if let Some(cell) = wb.sheets[node.0].cells.get_mut(&node.1) {
            cell.value = err("#CYCLE!");
        }
        report.cycles.push(node);
        report.updated.push(node);
    }
    Ok(report)
}
