//! Recursive-descent + Pratt parser for analytical SQL with strict nesting depth enforcement.

mod expr;
mod query;

use alloc::string::String;
use alloc::vec::Vec;

use crate::lang::CompileErrorKind;

use super::SqlError;
use super::ast::{ExprKind, SqlExpr, Stmt};
use super::lex::{Tok, Token};

pub(super) fn parse_statement(tokens: &[Token], max_depth: usize) -> Result<Stmt, SqlError> {
    let mut p = Parser {
        tokens,
        pos: 0,
        depth: 0,
        stmt_depth: 0,
        max_depth: max_depth.clamp(4, super::MAX_SQL_DEPTH),
    };
    let stmt = p.parse_stmt()?;
    p.eat(Tok::Semicolon);
    if !p.is_eof() {
        return Err(p.err_here("unexpected trailing tokens"));
    }
    Ok(stmt)
}

#[inline]
pub(super) fn expr(offset: usize, kind: ExprKind) -> SqlExpr {
    SqlExpr { kind, offset }
}

pub(super) struct Parser<'a> {
    tokens: &'a [Token],
    pub(super) pos: usize,
    depth: usize,
    stmt_depth: usize,
    max_depth: usize,
}

impl<'a> Parser<'a> {
    #[inline]
    pub(super) fn cur(&self) -> &'a Token {
        self.tokens
            .get(self.pos)
            .unwrap_or_else(|| self.tokens.last().unwrap())
    }
    #[inline]
    pub(super) fn peek(&self, ahead: usize) -> &'a Token {
        self.tokens
            .get(self.pos + ahead)
            .unwrap_or_else(|| self.tokens.last().unwrap())
    }
    #[inline]
    pub(super) fn offset(&self) -> usize {
        self.cur().offset
    }
    #[inline]
    pub(super) fn is_eof(&self) -> bool {
        matches!(self.cur().kind, Tok::Eof)
    }
    pub(super) fn err_here(&self, msg: impl Into<String>) -> SqlError {
        SqlError::new(self.offset(), CompileErrorKind::Syntax, msg)
    }
    pub(super) fn enter(&mut self) -> Result<(), SqlError> {
        self.depth += 1;
        if self.depth > self.max_depth {
            return Err(SqlError::new(
                self.offset(),
                CompileErrorKind::Depth,
                "maximum SQL nesting depth exceeded",
            ));
        }
        Ok(())
    }
    pub(super) fn check_chain_depth(&self, steps: usize, offset: usize) -> Result<(), SqlError> {
        if self.depth + steps > self.max_depth {
            return Err(SqlError::new(
                offset,
                CompileErrorKind::Depth,
                "maximum SQL nesting depth exceeded",
            ));
        }
        Ok(())
    }
    pub(super) fn enter_stmt(&mut self) -> Result<(), SqlError> {
        self.stmt_depth += 1;
        if self.stmt_depth > self.max_depth.min(super::MAX_SQL_STMT_DEPTH) {
            return Err(SqlError::new(
                self.offset(),
                CompileErrorKind::Depth,
                "maximum SQL subquery nesting depth exceeded",
            ));
        }
        self.enter()
    }
    pub(super) fn leave_stmt(&mut self) {
        self.stmt_depth = self.stmt_depth.saturating_sub(1);
        self.leave();
    }
    pub(super) fn leave(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }
    pub(super) fn bump(&mut self) -> &'a Token {
        let t = self.cur();
        if !matches!(t.kind, Tok::Eof) {
            self.pos += 1;
        }
        t
    }
    pub(super) fn eat(&mut self, expected: Tok) -> bool {
        if self.cur().kind == expected {
            self.pos += 1;
            true
        } else {
            false
        }
    }
    pub(super) fn expect(&mut self, expected: Tok, label: &str) -> Result<(), SqlError> {
        if self.eat(expected) {
            Ok(())
        } else {
            Err(self.err_here(alloc::format!("expected {label}")))
        }
    }
    pub(super) fn is_kw(&self, kw: &str) -> bool {
        matches!(&self.cur().kind, Tok::Ident(s) if s.eq_ignore_ascii_case(kw))
    }
    pub(super) fn peek_is_kw(&self, ahead: usize, kw: &str) -> bool {
        matches!(&self.peek(ahead).kind, Tok::Ident(s) if s.eq_ignore_ascii_case(kw))
    }
    pub(super) fn eat_kw(&mut self, kw: &str) -> bool {
        if self.is_kw(kw) {
            self.pos += 1;
            true
        } else {
            false
        }
    }
    pub(super) fn expect_kw(&mut self, kw: &str) -> Result<(), SqlError> {
        if self.eat_kw(kw) {
            Ok(())
        } else {
            Err(self.err_here(alloc::format!("expected keyword {kw}")))
        }
    }
    pub(super) fn parse_ident(&mut self) -> Result<(String, bool), SqlError> {
        match &self.cur().kind {
            Tok::Ident(s) => {
                let name = s.clone();
                self.pos += 1;
                Ok((name, false))
            }
            Tok::QuotedIdent(s) => {
                let name = s.clone();
                self.pos += 1;
                Ok((name, true))
            }
            _ => Err(self.err_here("expected identifier")),
        }
    }
    pub(super) fn parse_comma_list<T>(
        &mut self,
        mut f: impl FnMut(&mut Self) -> Result<T, SqlError>,
    ) -> Result<Vec<T>, SqlError> {
        let mut out = Vec::new();
        loop {
            out.push(f(self)?);
            if !self.eat(Tok::Comma) {
                break;
            }
        }
        Ok(out)
    }
    pub(super) fn parse_paren_list<T>(
        &mut self,
        f: impl FnMut(&mut Self) -> Result<T, SqlError>,
    ) -> Result<Vec<T>, SqlError> {
        self.expect(Tok::LParen, "'('")?;
        if self.eat(Tok::RParen) {
            return Ok(Vec::new());
        }
        let v = self.parse_comma_list(f)?;
        self.expect(Tok::RParen, "')'")?;
        Ok(v)
    }
    pub(super) fn parse_paren_idents(&mut self) -> Result<Vec<String>, SqlError> {
        self.parse_paren_list(|p| Ok(p.parse_ident()?.0))
    }
    pub(super) fn parse_expr_parens_list(&mut self) -> Result<Vec<SqlExpr>, SqlError> {
        self.parse_paren_list(|p| p.parse_expr(0))
    }

    pub(super) fn is_clause_keyword(&self) -> bool {
        let Tok::Ident(s) = &self.cur().kind else {
            return false;
        };
        matches!(
            s.to_ascii_lowercase().as_str(),
            "from"
                | "where"
                | "group"
                | "having"
                | "window"
                | "qualify"
                | "order"
                | "limit"
                | "offset"
                | "union"
                | "intersect"
                | "except"
                | "join"
                | "inner"
                | "left"
                | "right"
                | "full"
                | "cross"
                | "semi"
                | "anti"
                | "natural"
                | "on"
                | "using"
                | "into"
                | "set"
                | "when"
                | "then"
                | "else"
                | "end"
                | "as"
                | "and"
                | "or"
                | "fetch"
                | "for"
        )
    }

    pub(super) fn parse_optional_alias(&mut self) -> Result<Option<String>, SqlError> {
        if self.eat_kw("as") {
            return Ok(Some(self.parse_ident()?.0));
        }
        match &self.cur().kind {
            Tok::QuotedIdent(s) => {
                let n = s.clone();
                self.pos += 1;
                Ok(Some(n))
            }
            Tok::Ident(_) if !self.is_clause_keyword() => Ok(Some(self.parse_ident()?.0)),
            _ => Ok(None),
        }
    }

    pub(super) fn parse_optional_table_alias(
        &mut self,
    ) -> Result<(Option<String>, Vec<String>), SqlError> {
        let alias = self.parse_optional_alias()?;
        let cols = if alias.is_some() && self.cur().kind == Tok::LParen {
            self.parse_paren_idents()?
        } else {
            Vec::new()
        };
        Ok((alias, cols))
    }
}
