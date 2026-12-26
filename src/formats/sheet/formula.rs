//! Excel/ODS formula parser, dependency DAG builder, cycle detector, and topological recalculator.
//!
//! Pure `no_std + alloc`, `#![forbid(unsafe_code)]`, supporting A1 / `$A$1` references, ranges
//! (`A1:B10`), cross-sheet references (`Sheet2!A1`, `'My Sheet'!A1`), ODS OpenFormula bracketed
//! references (`[.A1:.B5]`), Excel operators and precedence, core spreadsheet functions, cycle
//! detection (`#CYCLE!`), and topological dirty-cell recalculation.

#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::collections::{BTreeMap, BTreeSet, VecDeque};
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::cmp::Ordering;

use super::dates::{date32_to_excel_serial, timestamp_us_to_excel_serial};
use super::{
    CellCoord, CellData, CellValue, SheetError, SheetLimits, WorkbookData, col_to_letters,
    format_cell_value, letters_to_col,
};

const MAX_FORMULA_NODES: usize = 4096;
const MAX_EVAL_CALL_DEPTH: usize = 128;
const MAX_LOOKUP_SCAN: usize = 1_048_576;
const MAX_DAG_EDGES: usize = 2_000_000;
const MAX_FORMULA_STR_BYTES: usize = 65_536;
const DEFAULT_MAX_EVAL_STEPS: usize = 2_000_000;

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
        *i += 1 + usize::from(matches!(bytes.get(*i + 1), Some(b'+' | b'-')));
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

fn copy_quoted(s: &str, i: &mut usize, q: u8, out: &mut String) {
    let start = *i;
    let _ = scan_quoted(s, i, q, None);
    out.push_str(&s[start..*i]);
}

fn push_utf8(s: &str, i: &mut usize, out: &mut String) {
    let ch = s[*i..].chars().next().unwrap();
    out.push(ch);
    *i += ch.len_utf8();
}

/// Normalizes an ODS OpenFormula (`of:=...` / `oooc:=...`) or Excel formula string into canonical
/// Excel formula syntax (without leading `=`).
#[doc(hidden)]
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
    let last_rbracket = s.rfind(']');
    while i < bytes.len() {
        match bytes[i] {
            b'"' => copy_quoted(s, &mut i, b'"', &mut out),
            b';' => {
                out.push(',');
                i += 1;
            }
            b'[' if last_rbracket.is_some_and(|rb| rb > i) => {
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
            _ => push_utf8(s, &mut i, &mut out),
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

/// Serializes a canonical Excel formula body into ODF 1.2 OpenFormula syntax (without `of:=`).
#[must_use]
pub(crate) fn excel_to_openformula(formula: &str) -> String {
    let (b, mut out, mut i) = (
        formula.as_bytes(),
        String::with_capacity(formula.len() + 16),
        0,
    );
    while i < b.len() {
        match b[i] {
            b'"' => copy_quoted(formula, &mut i, b'"', &mut out),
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
            _ => push_utf8(formula, &mut i, &mut out),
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
    let is_ref = |x: u8| x.is_ascii_alphanumeric() || x == b'$';
    let c1 = pre_c1.unwrap_or_else(|| {
        let s = *i;
        take_while(b, i, is_ref);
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
            take_while(b, i, is_ref);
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
            return Err(SheetError::LimitExceeded("formula exceeds max token count"));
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
                    return Err(SheetError::Formula("unterminated quoted literal"));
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
                    .map_err(|_| SheetError::Formula("invalid numeric literal"))?;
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
    let col = (i > cs && i - cs <= 3)
        .then(|| letters_to_col(&s[cs..i]))
        .flatten()
        .filter(|&c| c < super::DEFAULT_MAX_COLS as u32)?;
    let abs_row = b.get(i) == Some(&b'$');
    i += usize::from(abs_row);
    let rs = i;
    take_while(b, &mut i, |c| c.is_ascii_digit());
    let row_1 = (i > rs && i == b.len())
        .then(|| s[rs..].parse::<u32>().ok())
        .flatten()
        .filter(|&r| r > 0 && r <= super::DEFAULT_MAX_ROWS as u32)?;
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
        (self.nodes <= MAX_FORMULA_NODES)
            .then_some(())
            .ok_or(SheetError::LimitExceeded("formula exceeds max AST nodes"))
    }

    fn step_depth(&mut self, extra: usize) -> Result<(), SheetError> {
        if self.depth + extra > self.max_depth {
            return Err(SheetError::LimitExceeded("formula nesting depth exceeded"));
        }
        self.bump()
    }

    fn parse_expr(&mut self) -> Result<Expr, SheetError> {
        self.depth += 1;
        if self.depth > self.max_depth {
            return Err(SheetError::LimitExceeded("formula nesting depth exceeded"));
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
            self.step_depth(ops.len())?;
        }
        let (mut expr, mut post) = (self.parse_primary()?, 0usize);
        while matches!(self.peek(), Token::Percent) {
            self.next_tok();
            post += 1;
            self.step_depth(post)?;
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
                matches!(self.next_tok(), Token::RParen)
                    .then_some(inner)
                    .ok_or(SheetError::Formula("expected ')' in formula"))
            }
            Token::QuotedSheet(sheet) => {
                matches!(self.next_tok(), Token::Bang)
                    .then_some(())
                    .ok_or(SheetError::Formula("expected '!' after quoted sheet"))?;
                self.parse_ref_after_sheet(Some(sheet))
            }
            Token::Ident(ident) if matches!(self.peek(), Token::Bang) => {
                self.next_tok();
                self.parse_ref_after_sheet(Some(ident))
            }
            Token::Ident(ident) if matches!(self.peek(), Token::LParen) => {
                self.next_tok();
                let mut args = Vec::new();
                if !matches!(self.peek(), Token::RParen) {
                    loop {
                        args.push(self.parse_expr()?);
                        if !matches!(self.peek(), Token::Comma) {
                            break;
                        }
                        self.next_tok();
                    }
                }
                matches!(self.next_tok(), Token::RParen)
                    .then_some(Expr::Call {
                        name: ident.to_ascii_uppercase(),
                        args,
                    })
                    .ok_or(SheetError::Formula("expected ')' after function args"))
            }
            Token::Ident(ident) => match parse_cell_ref_token(&ident, None) {
                Some(cref) => self.maybe_range(cref),
                None => Ok(Expr::Error(String::from("#NAME?"))),
            },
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
    let mut parser = Parser {
        tokens: lex_formula(&normalize_formula(raw))?,
        pos: 0,
        depth: 0,
        max_depth: max_depth.max(4),
        nodes: 0,
    };
    let expr = parser.parse_expr()?;
    matches!(parser.peek(), Token::Eof)
        .then_some(expr)
        .ok_or(SheetError::Formula("trailing tokens in formula"))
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
            copy_quoted(formula, &mut i, b, &mut out);
        } else if b.is_ascii_digit()
            || (b == b'.' && bytes.get(i + 1).is_some_and(u8::is_ascii_digit))
        {
            let start = i;
            scan_number_literal(bytes, &mut i);
            out.push_str(&formula[start..i]);
        } else if b.is_ascii_alphabetic() || matches!(b, b'$' | b'_') {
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
            } else {
                out.push_str(tok);
            }
        } else {
            push_utf8(formula, &mut i, &mut out);
        }
    }
    out
}

#[derive(Clone, Copy)]
struct Rect {
    si: usize,
    r0: u32,
    r1: u32,
    c0: u32,
    c1: u32,
}

enum EvalErr {
    Cell(CellValue),
    FuelExhausted,
}

#[inline]
fn consume_fuel(fuel: &mut usize, cost: usize) -> Result<(), EvalErr> {
    match fuel.checked_sub(cost) {
        Some(rem) => {
            *fuel = rem;
            Ok(())
        }
        None => {
            *fuel = 0;
            Err(EvalErr::FuelExhausted)
        }
    }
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
        fuel: &mut usize,
        mut f: impl FnMut(CellCoord, &CellValue, &mut usize) -> Result<(), EvalErr>,
    ) -> Result<(), EvalErr> {
        for (&c, cd) in wb.sheets[self.si]
            .cells
            .range(CellCoord::new(self.r0, self.c0)..=CellCoord::new(self.r1, self.c1))
        {
            consume_fuel(fuel, 1)?;
            if c.col >= self.c0 && c.col <= self.c1 {
                f(c, &cd.value, fuel)?;
            }
        }
        Ok(())
    }

    fn lookup_1d(
        self,
        wb: &WorkbookData,
        needle: &CellValue,
        match_type: i64,
        fuel: &mut usize,
    ) -> Result<u32, EvalErr> {
        let is_vert = self.c0 == self.c1;
        let len = if is_vert { self.rows() } else { self.cols() } as usize;
        if len > MAX_LOOKUP_SCAN {
            return Err(EvalErr::Cell(err("#NUM!")));
        }
        let (sh, d1904) = (&wb.sheets[self.si], wb.date_1904);
        let off = |c: CellCoord| {
            if is_vert {
                c.row - self.r0
            } else {
                c.col - self.c0
            }
        };
        if match_type == 0
            && compare_cell_values(&CellValue::Empty, needle, d1904) == Ordering::Equal
        {
            for i in 0..len as u32 {
                consume_fuel(fuel, 1)?;
                let (r, c) = if is_vert {
                    (self.r0 + i, self.c0)
                } else {
                    (self.r0, self.c0 + i)
                };
                if compare_cell_values(sh.value_at(r, c), needle, d1904) == Ordering::Equal {
                    return Ok(i);
                }
            }
            return Err(EvalErr::Cell(err("#N/A")));
        }
        let stop = if match_type > 0 {
            Ordering::Greater
        } else {
            Ordering::Less
        };
        let mut best = None;
        let res = self.for_each(wb, fuel, |c, v, _| {
            if match_type == 0 {
                if compare_cell_values(v, needle, d1904) == Ordering::Equal {
                    best = Some(off(c));
                    return Err(EvalErr::Cell(CellValue::Empty));
                }
            } else if same_lookup_type(v, needle) {
                if compare_cell_values(v, needle, d1904) != stop {
                    best = Some(off(c));
                } else {
                    return Err(EvalErr::Cell(CellValue::Empty));
                }
            }
            Ok(())
        });
        if matches!(res, Err(EvalErr::FuelExhausted)) {
            return Err(EvalErr::FuelExhausted);
        }
        best.ok_or_else(|| EvalErr::Cell(err("#N/A")))
    }
}

struct EvalCtx<'a, 'f> {
    wb: &'a WorkbookData,
    sheet: usize,
    depth: usize,
    fuel: &'f mut usize,
}

impl EvalCtx<'_, '_> {
    #[inline]
    const fn d1904(&self) -> bool {
        self.wb.date_1904
    }
    fn eval(&mut self, e: &Expr) -> Result<CellValue, EvalErr> {
        eval_expr_ctx(e, self)
    }
    fn val(&mut self, e: &Expr) -> Result<CellValue, EvalErr> {
        let v = self.eval(e)?;
        if matches!(v, CellValue::Error(_)) {
            Err(EvalErr::Cell(v))
        } else {
            Ok(v)
        }
    }
    fn num(&mut self, e: &Expr) -> Result<f64, EvalErr> {
        to_number(&self.val(e)?, self.d1904()).ok_or_else(|| EvalErr::Cell(err("#VALUE!")))
    }
    fn bool(&mut self, e: &Expr) -> Result<bool, EvalErr> {
        to_bool(&self.val(e)?, self.d1904()).ok_or_else(|| EvalErr::Cell(err("#VALUE!")))
    }
    fn rect(&self, sheet: Option<&str>, s: &CellRef, e: &CellRef) -> Result<Rect, EvalErr> {
        let si = find_sheet_index(self.wb, sheet, self.sheet)
            .ok_or_else(|| EvalErr::Cell(err("#REF!")))?;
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

#[inline]
fn check_arity(args: &[Expr], lo: usize, hi: usize) -> Result<(), EvalErr> {
    (lo..=hi)
        .contains(&args.len())
        .then_some(())
        .ok_or_else(|| EvalErr::Cell(err("#VALUE!")))
}

#[inline]
fn offset_1based(base: u32, one_based: f64, limit: u32) -> Result<u32, EvalErr> {
    if !(1.0..=f64::from(limit)).contains(&one_based) {
        return Err(EvalErr::Cell(err("#REF!")));
    }
    (one_based as u32)
        .checked_sub(1)
        .and_then(|off| base.checked_add(off))
        .ok_or_else(|| EvalErr::Cell(err("#REF!")))
}

enum EvalFrame<'a> {
    Unary(UnaryOp),
    BinaryRhs { op: BinaryOp, rhs: &'a Expr },
    BinaryApply { op: BinaryOp, lhs: CellValue },
}

/// Evaluates a parsed formula [`Expr`] against `wb` in the context of sheet `sheet_idx`.
#[must_use]
pub fn eval_expr(expr: &Expr, wb: &WorkbookData, sheet_idx: usize) -> CellValue {
    let mut fuel = DEFAULT_MAX_EVAL_STEPS;
    let mut ctx = EvalCtx {
        wb,
        sheet: sheet_idx,
        depth: 0,
        fuel: &mut fuel,
    };
    match eval_expr_ctx(expr, &mut ctx) {
        Ok(v) | Err(EvalErr::Cell(v)) => v,
        Err(EvalErr::FuelExhausted) => err("#NUM!"),
    }
}

fn eval_expr_ctx(expr: &Expr, ctx: &mut EvalCtx<'_, '_>) -> Result<CellValue, EvalErr> {
    if ctx.depth > MAX_EVAL_CALL_DEPTH {
        return Ok(err("#VALUE!"));
    }
    let (mut frames, mut cur) = (Vec::new(), expr);
    loop {
        consume_fuel(ctx.fuel, 1)?;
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
            Expr::Call { name, args } => {
                let mut child_ctx = EvalCtx {
                    wb: ctx.wb,
                    sheet: ctx.sheet,
                    depth: ctx.depth + 1,
                    fuel: ctx.fuel,
                };
                match eval_function(name, args, &mut child_ctx) {
                    Ok(v) | Err(EvalErr::Cell(v)) => v,
                    Err(EvalErr::FuelExhausted) => return Err(EvalErr::FuelExhausted),
                }
            }
        };
        loop {
            match frames.pop() {
                None => return Ok(val),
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
    if libm::trunc(clean) == clean && clean >= (i64::MIN as f64) && clean < (i64::MAX as f64) {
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

#[inline]
fn to_text(v: &CellValue) -> String {
    format_cell_value(v, true)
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
            let (mut l, r) = (to_text(lv), to_text(rv));
            if l.len().saturating_add(r.len()) > MAX_FORMULA_STR_BYTES {
                return err("#VALUE!");
            }
            l.push_str(&r);
            CellValue::Str(l)
        }
        BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div | BinaryOp::Pow => {
            let (Some(a), Some(b)) = (to_number(lv, d1904), to_number(rv, d1904)) else {
                return err("#VALUE!");
            };
            match op {
                BinaryOp::Add => num_to_cell(a + b),
                BinaryOp::Sub => num_to_cell(a - b),
                BinaryOp::Mul => num_to_cell(a * b),
                BinaryOp::Div if b == 0.0 => err("#DIV/0!"),
                BinaryOp::Div => num_to_cell(a / b),
                BinaryOp::Pow => {
                    let r = if !a.is_finite() || !b.is_finite() || (a == 0.0 && b < 0.0) {
                        f64::NAN
                    } else if b == 0.0 {
                        1.0
                    } else {
                        libm::pow(a, b)
                    };
                    if r.is_finite() {
                        num_to_cell(r)
                    } else {
                        err("#NUM!")
                    }
                }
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
    ctx: &mut EvalCtx<'_, '_>,
    prop_err: bool,
    mut f: impl FnMut(&CellValue, bool) -> Result<(), EvalErr>,
) -> Result<(), EvalErr> {
    for arg in args {
        if let Expr::Range { sheet, start, end } = arg {
            let rect = ctx.rect(sheet.as_deref(), start, end)?;
            rect.for_each(ctx.wb, ctx.fuel, |_, v, _| {
                if prop_err && matches!(v, CellValue::Error(_)) {
                    return Err(EvalErr::Cell(v.clone()));
                }
                f(v, true)
            })?;
        } else {
            let v = ctx.eval(arg)?;
            if prop_err && matches!(v, CellValue::Error(_)) {
                return Err(EvalErr::Cell(v));
            }
            f(&v, false)?;
        }
    }
    Ok(())
}

fn visit_numeric_args(
    args: &[Expr],
    ctx: &mut EvalCtx<'_, '_>,
    mut f: impl FnMut(f64),
) -> Result<(), EvalErr> {
    let d1904 = ctx.d1904();
    visit_args(args, ctx, true, |v, from_range| {
        let n = if from_range {
            to_number_strict(v, d1904)
        } else {
            Some(to_number(v, d1904).ok_or_else(|| EvalErr::Cell(err("#VALUE!")))?)
        };
        if let Some(x) = n {
            f(x);
        }
        Ok(())
    })
}

fn eval_function(
    name: &str,
    args: &[Expr],
    ctx: &mut EvalCtx<'_, '_>,
) -> Result<CellValue, EvalErr> {
    let d1904 = ctx.d1904();
    match name {
        "SUM" | "AVERAGE" | "AVG" | "MIN" | "MAX" => {
            let (mut acc, mut cnt, mut best, is_min) = (0.0, 0u64, None::<f64>, name == "MIN");
            visit_numeric_args(args, ctx, |x| {
                acc += x;
                cnt += 1;
                best = Some(best.map_or(x, |b| if is_min { b.min(x) } else { b.max(x) }));
            })?;
            match name {
                "SUM" => Ok(num_to_cell(acc)),
                "MIN" | "MAX" => Ok(num_to_cell(best.unwrap_or(0.0))),
                _ if cnt == 0 => Err(EvalErr::Cell(err("#DIV/0!"))),
                _ => Ok(num_to_cell(acc / (cnt as f64))),
            }
        }
        "COUNT" | "COUNTA" => {
            let (mut cnt, all) = (0i64, name == "COUNTA");
            let res = visit_args(args, ctx, false, |v, from_range| {
                cnt += i64::from(if all {
                    !matches!(v, CellValue::Empty)
                } else if from_range {
                    to_number_strict(v, d1904).is_some()
                } else {
                    !matches!(v, CellValue::Empty | CellValue::Error(_))
                        && to_number(v, d1904).is_some()
                });
                Ok(())
            });
            if matches!(res, Err(EvalErr::FuelExhausted)) {
                return Err(EvalErr::FuelExhausted);
            }
            Ok(CellValue::Int(cnt))
        }
        "IF" => {
            check_arity(args, 2, 3)?;
            if ctx.bool(&args[0])? {
                ctx.eval(&args[1])
            } else if let Some(e) = args.get(2) {
                ctx.eval(e)
            } else {
                Ok(CellValue::Bool(false))
            }
        }
        "IFS" => {
            if args.is_empty() || !args.len().is_multiple_of(2) {
                return Err(EvalErr::Cell(err("#VALUE!")));
            }
            for p in args.as_chunks::<2>().0 {
                if ctx.bool(&p[0])? {
                    return ctx.eval(&p[1]);
                }
            }
            Err(EvalErr::Cell(err("#N/A")))
        }
        "IFERROR" => {
            check_arity(args, 2, 2)?;
            let v = ctx.eval(&args[0])?;
            if matches!(v, CellValue::Error(_)) {
                ctx.eval(&args[1])
            } else {
                Ok(v)
            }
        }
        "AND" | "OR" => {
            let (is_and, mut saw, mut acc) = (name == "AND", false, name == "AND");
            visit_args(args, ctx, true, |v, from_range| {
                let b = if from_range {
                    match v {
                        CellValue::Bool(b) => Some(*b),
                        CellValue::Int(i) => Some(*i != 0),
                        CellValue::Float(f) => f.is_finite().then_some(*f != 0.0),
                        _ => None,
                    }
                } else {
                    Some(to_bool(v, d1904).ok_or_else(|| EvalErr::Cell(err("#VALUE!")))?)
                };
                if let Some(bv) = b {
                    saw = true;
                    acc = if is_and { acc && bv } else { acc || bv };
                }
                Ok(())
            })?;
            saw.then_some(CellValue::Bool(acc))
                .ok_or_else(|| EvalErr::Cell(err("#VALUE!")))
        }
        "NOT" => {
            check_arity(args, 1, 1)?;
            let v = ctx.val(&args[0])?;
            to_bool(&v, d1904)
                .map(|b| CellValue::Bool(!b))
                .ok_or_else(|| EvalErr::Cell(err("#VALUE!")))
        }
        "ABS" => {
            check_arity(args, 1, 1)?;
            let v = ctx.val(&args[0])?;
            to_number(&v, d1904)
                .map(|n| num_to_cell(n.abs()))
                .ok_or_else(|| EvalErr::Cell(err("#VALUE!")))
        }
        "LEN" => {
            check_arity(args, 1, 1)?;
            Ok(CellValue::Int(
                to_text(&ctx.val(&args[0])?).chars().count() as i64
            ))
        }
        "UPPER" => {
            check_arity(args, 1, 1)?;
            Ok(CellValue::Str(to_text(&ctx.val(&args[0])?).to_uppercase()))
        }
        "LOWER" => {
            check_arity(args, 1, 1)?;
            Ok(CellValue::Str(to_text(&ctx.val(&args[0])?).to_lowercase()))
        }
        "TRIM" => {
            check_arity(args, 1, 1)?;
            Ok(CellValue::Str(
                to_text(&ctx.val(&args[0])?)
                    .split(' ')
                    .filter(|w| !w.is_empty())
                    .collect::<Vec<_>>()
                    .join(" "),
            ))
        }
        "ROUND" => {
            check_arity(args, 2, 2)?;
            let (x, dt) = (ctx.num(&args[0])?, libm::trunc(ctx.num(&args[1])?));
            if dt > 308.0 {
                return Ok(num_to_cell(x));
            }
            if dt < -308.0 {
                return Ok(CellValue::Int(0));
            }
            let f = libm::pow(10.0, dt.abs());
            let out = if dt >= 0.0 {
                let s = x * f;
                if s.is_finite() { libm::round(s) / f } else { x }
            } else {
                libm::round(x / f) * f
            };
            Ok(num_to_cell(out))
        }
        "FLOOR" | "CEILING" => {
            check_arity(args, 1, 2)?;
            let is_floor = name == "FLOOR";
            let x = ctx.num(&args[0])?;
            let sig = match args.get(1) {
                Some(e) => ctx.num(e)?,
                None => 1.0,
            };
            if sig == 0.0 {
                return if is_floor {
                    Err(EvalErr::Cell(err("#DIV/0!")))
                } else {
                    Ok(CellValue::Int(0))
                };
            }
            if x > 0.0 && sig < 0.0 {
                return Err(EvalErr::Cell(err("#NUM!")));
            }
            let round = if is_floor { libm::floor } else { libm::ceil };
            Ok(num_to_cell(round(x / sig) * sig))
        }
        "LEFT" | "RIGHT" => {
            check_arity(args, 1, 2)?;
            let s = to_text(&ctx.val(&args[0])?);
            let nf = match args.get(1) {
                Some(e) => ctx.num(e)?,
                None => 1.0,
            };
            if nf < 0.0 {
                return Err(EvalErr::Cell(err("#VALUE!")));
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
            check_arity(args, 3, 3)?;
            let s = to_text(&ctx.val(&args[0])?);
            let (st, ln) = (
                libm::trunc(ctx.num(&args[1])?),
                libm::trunc(ctx.num(&args[2])?),
            );
            if st < 1.0 || ln < 0.0 {
                return Err(EvalErr::Cell(err("#VALUE!")));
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
                    return Err(EvalErr::Cell(err("#VALUE!")));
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
        _ => Err(EvalErr::Cell(err("#NAME?"))),
    }
}

#[inline]
fn f64_to_usize_sat(v: f64) -> usize {
    let t = libm::trunc(v);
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

fn eval_vlookup(args: &[Expr], ctx: &mut EvalCtx<'_, '_>) -> Result<CellValue, EvalErr> {
    check_arity(args, 3, 4)?;
    let (needle, col_t) = (ctx.val(&args[0])?, libm::trunc(ctx.num(&args[2])?));
    if !col_t.is_finite() || col_t < 1.0 {
        return Err(EvalErr::Cell(err("#VALUE!")));
    }
    let mt = i64::from(match args.get(3) {
        Some(e) => ctx.bool(e)?,
        None => true,
    });
    let Expr::Range { sheet, start, end } = &args[1] else {
        if col_t != 1.0 {
            return Err(EvalErr::Cell(err("#REF!")));
        }
        let v = ctx.eval(&args[1])?;
        return match_scalar(&v, &needle, mt, ctx.d1904())
            .then_some(v)
            .ok_or_else(|| EvalErr::Cell(err("#N/A")));
    };
    let r = ctx.rect(sheet.as_deref(), start, end)?;
    let col = offset_1based(r.c0, col_t, r.cols())?;
    let ro = Rect { c1: r.c0, ..r }.lookup_1d(ctx.wb, &needle, mt, ctx.fuel)?;
    let row =
        r.r0.checked_add(ro)
            .ok_or_else(|| EvalErr::Cell(err("#REF!")))?;
    Ok(ctx.wb.sheets[r.si].value_at(row, col).clone())
}

fn eval_index(args: &[Expr], ctx: &mut EvalCtx<'_, '_>) -> Result<CellValue, EvalErr> {
    check_arity(args, 2, 3)?;
    let row_t = libm::trunc(ctx.num(&args[1])?);
    let col_t = match args.get(2) {
        Some(e) => Some(libm::trunc(ctx.num(e)?)),
        None => None,
    };
    let Expr::Range { sheet, start, end } = &args[0] else {
        let v = ctx.eval(&args[0])?;
        return (row_t == 1.0 && col_t.unwrap_or(1.0) == 1.0)
            .then_some(v)
            .ok_or_else(|| EvalErr::Cell(err("#REF!")));
    };
    let rect = ctx.rect(sheet.as_deref(), start, end)?;
    let (r, c) = match col_t {
        Some(ct) => (row_t, ct),
        None if rect.r0 == rect.r1 => (1.0, row_t),
        None => (row_t, 1.0),
    };
    let (row, col) = (
        offset_1based(rect.r0, r, rect.rows())?,
        offset_1based(rect.c0, c, rect.cols())?,
    );
    Ok(ctx.wb.sheets[rect.si].value_at(row, col).clone())
}

fn eval_match(args: &[Expr], ctx: &mut EvalCtx<'_, '_>) -> Result<CellValue, EvalErr> {
    check_arity(args, 2, 3)?;
    let needle = ctx.val(&args[0])?;
    let mt = match args.get(2) {
        Some(e) => libm::trunc(ctx.num(e)?) as i64,
        None => 1,
    };
    let Expr::Range { sheet, start, end } = &args[1] else {
        let v = ctx.eval(&args[1])?;
        return match_scalar(&v, &needle, mt, ctx.d1904())
            .then_some(CellValue::Int(1))
            .ok_or_else(|| EvalErr::Cell(err("#N/A")));
    };
    let r = ctx.rect(sheet.as_deref(), start, end)?;
    if r.r1 > r.r0 && r.c1 > r.c0 {
        return Err(EvalErr::Cell(err("#N/A")));
    }
    Ok(CellValue::Int(
        i64::from(r.lookup_1d(ctx.wb, &needle, mt, ctx.fuel)?) + 1,
    ))
}

fn wildcard_match_ci(pattern: &str, text: &str, fuel: &mut usize) -> Result<bool, EvalErr> {
    consume_fuel(fuel, pattern.len().saturating_add(text.len()).max(1))?;
    let (mut pat, mut chars, mut has_qmark) = (Vec::<(u8, char)>::new(), pattern.chars(), false);
    while let Some(c) = chars.next() {
        match c {
            '~' => pat.push((0, chars.next().unwrap_or('~').to_ascii_lowercase())),
            '*' if pat.last().map(|t| t.0) != Some(2) => pat.push((2, '*')),
            '*' => {}
            '?' => {
                has_qmark = true;
                pat.push((1, '?'));
            }
            _ => pat.push((0, c.to_ascii_lowercase())),
        }
    }
    if !has_qmark {
        let txt_lower: String = text.chars().map(|c| c.to_ascii_lowercase()).collect();
        let mut segs: Vec<String> = Vec::new();
        let mut cur = String::new();
        let mut saw_star = false;
        for &(kind, ch) in &pat {
            if kind == 2 {
                saw_star = true;
                segs.push(core::mem::take(&mut cur));
            } else {
                cur.push(ch);
            }
        }
        segs.push(cur);
        if !saw_star {
            return Ok(txt_lower == segs[0]);
        }
        let Some(rest) = txt_lower.strip_prefix(segs[0].as_str()) else {
            return Ok(false);
        };
        let Some(mut mid) = rest.strip_suffix(segs[segs.len() - 1].as_str()) else {
            return Ok(false);
        };
        for seg in &segs[1..segs.len() - 1] {
            if seg.is_empty() {
                continue;
            }
            let Some(idx) = mid.find(seg.as_str()) else {
                return Ok(false);
            };
            mid = &mid[idx + seg.len()..];
        }
        return Ok(true);
    }
    let txt: Vec<char> = text.chars().map(|c| c.to_ascii_lowercase()).collect();
    let (mut pi, mut ti, mut star) = (0, 0, None::<(usize, usize)>);
    while ti < txt.len() {
        consume_fuel(fuel, 1)?;
        match pat.get(pi) {
            Some(&(2, _)) => (star, pi) = (Some((pi, ti)), pi + 1),
            Some(&(1, _)) => (pi, ti) = (pi + 1, ti + 1),
            Some(&(0, ch)) if ch == txt[ti] => (pi, ti) = (pi + 1, ti + 1),
            _ => {
                let Some((sp, st)) = star else {
                    return Ok(false);
                };
                (star, ti, pi) = (Some((sp, st + 1)), st + 1, sp + 1);
            }
        }
    }
    Ok(pat[pi..].iter().all(|&(k, _)| k == 2))
}

fn matches_criteria(
    val: &CellValue,
    crit: &CellValue,
    d1904: bool,
    fuel: &mut usize,
) -> Result<bool, EvalErr> {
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
                return Ok(to_number_strict(val, d1904)
                    .and_then(|vn| vn.partial_cmp(&num))
                    .is_some_and(|o| apply_ord(op, o)));
            }
            return Ok(matches!(val, CellValue::Str(vs) if apply_ord(op, cmp_ascii_ci(vs, rhs))));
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
            match val {
                CellValue::Str(vs) => wildcard_match_ci(rhs, vs, fuel)?,
                _ => false,
            }
        };
        return Ok(if op == BinaryOp::Ne { !eq } else { eq });
    }
    Ok(match crit {
        CellValue::Empty => {
            matches!(val, CellValue::Empty) || to_number_strict(val, d1904) == Some(0.0)
        }
        CellValue::Bool(cb) => matches!(val, CellValue::Bool(vb) if vb == cb),
        CellValue::Error(ce) => matches!(val, CellValue::Error(ve) if ve.eq_ignore_ascii_case(ce)),
        _ => to_number_strict(crit, d1904).is_some_and(|cn| eq_num(val, cn)),
    })
}

fn eval_countif(args: &[Expr], ctx: &mut EvalCtx<'_, '_>) -> Result<CellValue, EvalErr> {
    check_arity(args, 2, 2)?;
    let crit = ctx.val(&args[1])?;
    let d1904 = ctx.d1904();
    let Expr::Range { sheet, start, end } = &args[0] else {
        let v = ctx.eval(&args[0])?;
        return Ok(CellValue::Int(i64::from(matches_criteria(
            &v, &crit, d1904, ctx.fuel,
        )?)));
    };
    let r = ctx.rect(sheet.as_deref(), start, end)?;
    let (empty_hit, mut cnt) = (
        matches_criteria(&CellValue::Empty, &crit, d1904, ctx.fuel)?,
        0u64,
    );
    let res = r.for_each(ctx.wb, ctx.fuel, |_, v, fuel| {
        cnt += u64::from(matches_criteria(v, &crit, d1904, fuel)? != empty_hit);
        Ok(())
    });
    if matches!(res, Err(EvalErr::FuelExhausted)) {
        return Err(EvalErr::FuelExhausted);
    }
    let res = if empty_hit {
        u64::from(r.rows())
            .saturating_mul(u64::from(r.cols()))
            .saturating_sub(cnt)
    } else {
        cnt
    };
    Ok(CellValue::Int(res as i64))
}

fn eval_sumif(args: &[Expr], ctx: &mut EvalCtx<'_, '_>) -> Result<CellValue, EvalErr> {
    check_arity(args, 2, 3)?;
    let crit = ctx.val(&args[1])?;
    let d1904 = ctx.d1904();
    let Expr::Range { sheet, start, end } = &args[0] else {
        let cv = ctx.eval(&args[0])?;
        let sv = match args.get(2) {
            Some(e) => ctx.eval(e)?,
            None => cv.clone(),
        };
        let n = if matches_criteria(&cv, &crit, d1904, ctx.fuel)? {
            to_number_strict(&sv, d1904).unwrap_or(0.0)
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
            find_sheet_index(ctx.wb, c.sheet.as_deref(), ctx.sheet)
                .ok_or_else(|| EvalErr::Cell(err("#REF!")))?,
            c.row,
            c.col,
        ),
        Some(_) => return Err(EvalErr::Cell(err("#VALUE!"))),
    };
    let sr = Rect {
        si: ssi,
        r0: sr0,
        r1: sr0.saturating_add(cr.r1 - cr.r0),
        c0: sc0,
        c1: sc0.saturating_add(cr.c1 - cr.c0),
    };
    let mut acc = 0.0;
    let res = sr.for_each(ctx.wb, ctx.fuel, |c, sv, fuel| {
        if let Some(n) = to_number_strict(sv, d1904) {
            let cv = if args.len() == 2 {
                sv
            } else {
                ctx.wb.sheets[cr.si].value_at(cr.r0 + (c.row - sr0), cr.c0 + (c.col - sc0))
            };
            if matches_criteria(cv, &crit, d1904, fuel)? {
                acc += n;
            }
        }
        Ok(())
    });
    if matches!(res, Err(EvalErr::FuelExhausted)) {
        return Err(EvalErr::FuelExhausted);
    }
    Ok(num_to_cell(acc))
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

/// Performs dependency-DAG topological recalculation over all formula cells (`None`) or only over
/// `dirty` cells and their transitive dependents (`Some(...)`).
pub fn recalculate_workbook(
    wb: &mut WorkbookData,
    dirty: Option<&[(usize, CellCoord)]>,
    limits: &SheetLimits,
) -> Result<RecalcReport, SheetError> {
    type NodeKey = (usize, CellCoord);
    type NodeInfo = (Option<Expr>, BTreeSet<NodeKey>, Vec<Rect>);

    let mut nodes = BTreeMap::<NodeKey, NodeInfo>::new();
    let (mut rev_point, mut rev_ranges) = (
        BTreeMap::<NodeKey, Vec<NodeKey>>::new(),
        BTreeMap::<usize, Vec<(Rect, NodeKey)>>::new(),
    );
    for (si, sheet) in wb.sheets.iter().enumerate() {
        for (&coord, cell) in &sheet.cells {
            let Some(ref ftext) = cell.formula else {
                continue;
            };
            let (key, mut pts, mut rngs) = ((si, coord), BTreeSet::new(), Vec::new());
            let ast = parse_formula(ftext, limits.max_formula_depth).ok();
            if let Some(ref expr) = ast {
                collect_expr_deps(expr, wb, si, &mut pts, &mut rngs);
                if dirty.is_some() {
                    for &d in &pts {
                        rev_point.entry(d).or_default().push(key);
                    }
                    for &rd in &rngs {
                        rev_ranges.entry(rd.si).or_default().push((rd, key));
                    }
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
            let mut vis: BTreeSet<NodeKey> = seeds.iter().copied().collect();
            let mut q: VecDeque<NodeKey> = vis.iter().copied().collect();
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

    let (mut in_deg, mut sub_rev, mut edges, mut scan_steps) = (
        BTreeMap::new(),
        BTreeMap::<NodeKey, Vec<NodeKey>>::new(),
        0usize,
        0usize,
    );
    for &node in &target {
        let (mut deg, mut seen) = (0usize, BTreeSet::new());
        let mut add = |d: NodeKey| -> Result<(), SheetError> {
            if seen.insert(d) {
                deg += 1;
                edges += 1;
                if edges > MAX_DAG_EDGES {
                    return Err(SheetError::LimitExceeded("formula DAG edge limit exceeded"));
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
                scan_steps += 1;
                if scan_steps > MAX_DAG_EDGES {
                    return Err(SheetError::LimitExceeded(
                        "formula DAG dependency scan limit exceeded",
                    ));
                }
                if rd.contains(d.1) {
                    add(d)?;
                }
            }
        }
        in_deg.insert(node, deg);
    }

    let mut ready: VecDeque<NodeKey> = in_deg
        .iter()
        .filter(|&(_, &d)| d == 0)
        .map(|(&k, _)| k)
        .collect();
    let (mut report, mut evaluated, mut fuel) = (
        RecalcReport::default(),
        BTreeSet::new(),
        DEFAULT_MAX_EVAL_STEPS,
    );
    while let Some(node) = ready.pop_front() {
        evaluated.insert(node);
        let new_val = match nodes[&node].0.as_ref() {
            None => err("#VALUE!"),
            Some(a) => {
                let mut ctx = EvalCtx {
                    wb,
                    sheet: node.0,
                    depth: 0,
                    fuel: &mut fuel,
                };
                match eval_expr_ctx(a, &mut ctx) {
                    Ok(v) | Err(EvalErr::Cell(v)) => v,
                    Err(EvalErr::FuelExhausted) => {
                        return Err(SheetError::LimitExceeded(
                            "formula evaluation step limit exceeded",
                        ));
                    }
                }
            }
        };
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
