//! Recursive-descent + Pratt parser for analytical SQL with strict nesting depth enforcement.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::ir::{
    BinaryOp, FrameBound, FrameExclude, FrameInterval, FrameKind, JoinKind, NullTreatment,
    SetOpKind, UnaryOp,
};
use crate::lang::CompileErrorKind;
use crate::model::columnar::{LogicalType, ScalarValue, TimeUnit};

use super::SqlError;
use super::ast::*;
use super::lex::{Tok, Token};

pub(super) fn parse_statement(tokens: &[Token], max_depth: usize) -> Result<Stmt, SqlError> {
    let mut p = Parser {
        tokens,
        pos: 0,
        depth: 0,
        max_depth: max_depth.max(4),
    };
    let stmt = p.parse_stmt()?;
    p.eat(Tok::Semicolon);
    if !p.is_eof() {
        return Err(p.err_here("unexpected trailing tokens"));
    }
    Ok(stmt)
}

#[inline]
fn expr(offset: usize, kind: ExprKind) -> SqlExpr {
    SqlExpr { kind, offset }
}

struct Parser<'a> {
    tokens: &'a [Token],
    pos: usize,
    depth: usize,
    max_depth: usize,
}

impl<'a> Parser<'a> {
    #[inline]
    fn cur(&self) -> &'a Token {
        self.tokens
            .get(self.pos)
            .unwrap_or_else(|| self.tokens.last().unwrap())
    }
    #[inline]
    fn peek(&self, ahead: usize) -> &'a Token {
        self.tokens
            .get(self.pos + ahead)
            .unwrap_or_else(|| self.tokens.last().unwrap())
    }
    #[inline]
    fn offset(&self) -> usize {
        self.cur().offset
    }
    #[inline]
    fn is_eof(&self) -> bool {
        matches!(self.cur().kind, Tok::Eof)
    }
    fn err_here(&self, msg: impl Into<String>) -> SqlError {
        SqlError::new(self.offset(), CompileErrorKind::Syntax, msg)
    }
    fn enter(&mut self) -> Result<(), SqlError> {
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
    fn leave(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }
    fn bump(&mut self) -> &'a Token {
        let t = self.cur();
        if !matches!(t.kind, Tok::Eof) {
            self.pos += 1;
        }
        t
    }
    fn eat(&mut self, expected: Tok) -> bool {
        if self.cur().kind == expected {
            self.pos += 1;
            true
        } else {
            false
        }
    }
    fn expect(&mut self, expected: Tok, label: &str) -> Result<(), SqlError> {
        if self.eat(expected) {
            Ok(())
        } else {
            Err(self.err_here(alloc::format!("expected {label}")))
        }
    }
    fn is_kw(&self, kw: &str) -> bool {
        matches!(&self.cur().kind, Tok::Ident(s) if s.eq_ignore_ascii_case(kw))
    }
    fn peek_is_kw(&self, ahead: usize, kw: &str) -> bool {
        matches!(&self.peek(ahead).kind, Tok::Ident(s) if s.eq_ignore_ascii_case(kw))
    }
    fn eat_kw(&mut self, kw: &str) -> bool {
        if self.is_kw(kw) {
            self.pos += 1;
            true
        } else {
            false
        }
    }
    fn expect_kw(&mut self, kw: &str) -> Result<(), SqlError> {
        if self.eat_kw(kw) {
            Ok(())
        } else {
            Err(self.err_here(alloc::format!("expected keyword {kw}")))
        }
    }
    fn parse_ident(&mut self) -> Result<(String, bool), SqlError> {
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
    fn parse_comma_list<T>(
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
    fn parse_paren_idents(&mut self) -> Result<Vec<String>, SqlError> {
        self.expect(Tok::LParen, "'('")?;
        let out = if self.eat(Tok::RParen) {
            Vec::new()
        } else {
            let v = self.parse_comma_list(|p| Ok(p.parse_ident()?.0))?;
            self.expect(Tok::RParen, "')'")?;
            v
        };
        Ok(out)
    }
    fn parse_expr_parens_list(&mut self) -> Result<Vec<SqlExpr>, SqlError> {
        self.expect(Tok::LParen, "'('")?;
        let out = if self.eat(Tok::RParen) {
            Vec::new()
        } else {
            let v = self.parse_comma_list(|p| p.parse_expr(0))?;
            self.expect(Tok::RParen, "')'")?;
            v
        };
        Ok(out)
    }

    fn is_clause_keyword(&self) -> bool {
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

    fn parse_optional_alias(&mut self) -> Result<Option<String>, SqlError> {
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

    fn parse_optional_table_alias(&mut self) -> Result<(Option<String>, Vec<String>), SqlError> {
        let alias = self.parse_optional_alias()?;
        let cols = if alias.is_some() && self.cur().kind == Tok::LParen {
            self.parse_paren_idents()?
        } else {
            Vec::new()
        };
        Ok((alias, cols))
    }

    // ========================================================================
    // Statements
    // ========================================================================

    fn parse_stmt(&mut self) -> Result<Stmt, SqlError> {
        self.enter()?;
        let res = self.parse_stmt_inner();
        self.leave();
        res
    }

    fn parse_table_or_stmt(&mut self) -> Result<Stmt, SqlError> {
        if self.is_kw("select")
            || self.is_kw("with")
            || self.is_kw("values")
            || self.is_kw("pivot")
            || self.is_kw("unpivot")
            || self.cur().kind == Tok::LParen
        {
            self.parse_stmt()
        } else {
            let tbl = self.parse_table_factor()?;
            Ok(Stmt::Select(Box::new(SelectStmt {
                distinct: DistinctClause::None,
                items: vec![SelectItem::Wildcard {
                    table: None,
                    exclude: Vec::new(),
                    replace: Vec::new(),
                }],
                from: Some(tbl),
                where_expr: None,
                group_by: GroupByClause::None,
                having: None,
                windows: Vec::new(),
                qualify: None,
                order_by: Vec::new(),
                limit: None,
                offset: 0,
            })))
        }
    }

    fn parse_stmt_inner(&mut self) -> Result<Stmt, SqlError> {
        if self.eat_kw("explain") {
            let analyze = self.eat_kw("analyze");
            return Ok(Stmt::Explain {
                analyze,
                inner: Box::new(self.parse_stmt()?),
            });
        }
        if self.eat_kw("describe") || self.eat_kw("desc") {
            return Ok(Stmt::Describe(Box::new(self.parse_table_or_stmt()?)));
        }
        if self.eat_kw("summarize") {
            return Ok(Stmt::Summarize(Box::new(self.parse_table_or_stmt()?)));
        }
        if self.eat_kw("with") {
            return self.parse_with();
        }
        if self.is_kw("pivot") {
            return Ok(Stmt::Pivot(Box::new(self.parse_pivot()?)));
        }
        if self.is_kw("unpivot") {
            return Ok(Stmt::Unpivot(Box::new(self.parse_unpivot()?)));
        }
        self.parse_set_op()
    }

    fn parse_with(&mut self) -> Result<Stmt, SqlError> {
        let recursive = self.eat_kw("recursive");
        let ctes = self.parse_comma_list(|p| {
            let (name, _) = p.parse_ident()?;
            let columns = if p.cur().kind == Tok::LParen {
                p.parse_paren_idents()?
            } else {
                Vec::new()
            };
            let using_key = if p.eat_kw("using") {
                p.expect_kw("key")?;
                p.parse_paren_idents()?
            } else {
                Vec::new()
            };
            p.expect_kw("as")?;
            let _ = p.eat_kw("not");
            let _ = p.eat_kw("materialized");
            p.expect(Tok::LParen, "'('")?;
            let body = p.parse_stmt()?;
            p.expect(Tok::RParen, "')'")?;
            Ok(Cte {
                name,
                columns,
                using_key,
                body,
            })
        })?;
        Ok(Stmt::With {
            recursive,
            ctes,
            body: Box::new(self.parse_stmt()?),
        })
    }

    fn parse_set_op(&mut self) -> Result<Stmt, SqlError> {
        let (mut left, mut last_paren) = self.parse_intersect_op()?;
        let mut is_set_op = matches!(left, Stmt::SetOp { .. });
        while self.is_kw("union") || self.is_kw("except") {
            let kind = if self.eat_kw("union") {
                SetOpKind::Union
            } else {
                self.expect_kw("except")?;
                SetOpKind::Except
            };
            let all = if self.eat_kw("all") {
                true
            } else {
                let _ = self.eat_kw("distinct");
                false
            };
            let (right, r_paren) = self.parse_intersect_op()?;
            last_paren = r_paren;
            is_set_op = true;
            left = Stmt::SetOp {
                kind,
                all,
                left: Box::new(left),
                right: Box::new(right),
                order_by: Vec::new(),
                limit: None,
                offset: 0,
            };
        }
        if is_set_op
            && let Stmt::SetOp {
                ref mut order_by,
                ref mut limit,
                ref mut offset,
                ref mut right,
                ..
            } = left
        {
            if !last_paren {
                let mut cur = right.as_mut();
                while let Stmt::SetOp { right: r, .. } = cur {
                    cur = r.as_mut();
                }
                if let Stmt::Select(sel) = cur {
                    if !sel.order_by.is_empty() && order_by.is_empty() {
                        *order_by = core::mem::take(&mut sel.order_by);
                    }
                    if sel.limit.is_some() && limit.is_none() {
                        *limit = sel.limit.take();
                    }
                    if sel.offset != 0 && *offset == 0 {
                        *offset = core::mem::take(&mut sel.offset);
                    }
                }
            }
            if self.is_kw("order") {
                *order_by = self.parse_order_by()?;
            }
            let (lim, off) = self.parse_limit_offset()?;
            if lim.is_some() {
                *limit = lim;
            }
            if off != 0 {
                *offset = off;
            }
        }
        Ok(left)
    }

    fn parse_intersect_op(&mut self) -> Result<(Stmt, bool), SqlError> {
        let (mut left, mut last_paren) = self.parse_query_term()?;
        while self.eat_kw("intersect") {
            let all = if self.eat_kw("all") {
                true
            } else {
                let _ = self.eat_kw("distinct");
                false
            };
            let (right, r_paren) = self.parse_query_term()?;
            last_paren = r_paren;
            left = Stmt::SetOp {
                kind: SetOpKind::Intersect,
                all,
                left: Box::new(left),
                right: Box::new(right),
                order_by: Vec::new(),
                limit: None,
                offset: 0,
            };
        }
        Ok((left, last_paren))
    }

    fn parse_query_term(&mut self) -> Result<(Stmt, bool), SqlError> {
        if self.eat(Tok::LParen) {
            let inner = self.parse_stmt()?;
            self.expect(Tok::RParen, "')'")?;
            return Ok((inner, true));
        }
        let stmt = if self.eat_kw("values") {
            Stmt::Values(self.parse_comma_list(Self::parse_expr_parens_list)?)
        } else if self.is_kw("pivot") {
            Stmt::Pivot(Box::new(self.parse_pivot()?))
        } else if self.is_kw("unpivot") {
            Stmt::Unpivot(Box::new(self.parse_unpivot()?))
        } else {
            self.parse_select()?
        };
        Ok((stmt, false))
    }

    fn parse_select(&mut self) -> Result<Stmt, SqlError> {
        let mut from = if self.eat_kw("from") {
            Some(self.parse_from_clause()?)
        } else {
            None
        };
        let (distinct, items) = if self.eat_kw("select") {
            let distinct = if self.eat_kw("distinct") {
                if self.eat_kw("on") {
                    DistinctClause::On(self.parse_expr_parens_list()?)
                } else {
                    DistinctClause::All
                }
            } else {
                let _ = self.eat_kw("all");
                DistinctClause::None
            };
            (distinct, self.parse_select_items()?)
        } else if from.is_some() {
            (
                DistinctClause::None,
                vec![SelectItem::Wildcard {
                    table: None,
                    exclude: Vec::new(),
                    replace: Vec::new(),
                }],
            )
        } else {
            return Err(self.err_here("expected SELECT, VALUES, WITH, PIVOT, or FROM"));
        };
        if from.is_none() && self.eat_kw("from") {
            from = Some(self.parse_from_clause()?);
        }
        let where_expr = if self.eat_kw("where") {
            Some(self.parse_expr(0)?)
        } else {
            None
        };
        let group_by = if self.eat_kw("group") {
            self.expect_kw("by")?;
            self.parse_group_by()?
        } else {
            GroupByClause::None
        };
        let having = if self.eat_kw("having") {
            Some(self.parse_expr(0)?)
        } else {
            None
        };
        let windows = if self.eat_kw("window") {
            self.parse_comma_list(|p| {
                let (name, _) = p.parse_ident()?;
                p.expect_kw("as")?;
                Ok(NamedWindow {
                    name,
                    spec: p.parse_window_spec_parens()?,
                })
            })?
        } else {
            Vec::new()
        };
        let qualify = if self.eat_kw("qualify") {
            Some(self.parse_expr(0)?)
        } else {
            None
        };
        let order_by = if self.is_kw("order") {
            self.parse_order_by()?
        } else {
            Vec::new()
        };
        let (limit, offset) = self.parse_limit_offset()?;
        Ok(Stmt::Select(Box::new(SelectStmt {
            distinct,
            items,
            from,
            where_expr,
            group_by,
            having,
            windows,
            qualify,
            order_by,
            limit,
            offset,
        })))
    }

    fn parse_select_items(&mut self) -> Result<Vec<SelectItem>, SqlError> {
        let mut items = Vec::new();
        loop {
            if self.eat(Tok::Star) {
                items.push(self.parse_wildcard_modifiers(None)?);
            } else if matches!(self.cur().kind, Tok::Ident(_) | Tok::QuotedIdent(_))
                && self.peek(1).kind == Tok::Dot
                && self.peek(2).kind == Tok::Star
            {
                let (tbl, _) = self.parse_ident()?;
                self.bump();
                self.bump();
                items.push(self.parse_wildcard_modifiers(Some(tbl))?);
            } else {
                let expr = self.parse_expr(0)?;
                let alias = self.parse_optional_alias()?;
                items.push(SelectItem::Expr { expr, alias });
            }
            if !self.eat(Tok::Comma)
                || self.is_eof()
                || self.is_clause_keyword()
                || self.cur().kind == Tok::RParen
            {
                break;
            }
        }
        Ok(items)
    }

    fn parse_wildcard_modifiers(&mut self, table: Option<String>) -> Result<SelectItem, SqlError> {
        let (mut exclude, mut replace) = (Vec::new(), Vec::new());
        loop {
            if self.eat_kw("exclude") {
                if self.cur().kind == Tok::LParen {
                    exclude.extend(self.parse_paren_idents()?);
                } else {
                    exclude.push(self.parse_ident()?.0);
                }
            } else if self.eat_kw("replace") {
                self.expect(Tok::LParen, "'('")?;
                replace.extend(self.parse_comma_list(|p| {
                    let e = p.parse_expr(0)?;
                    p.expect_kw("as")?;
                    Ok((e, p.parse_ident()?.0))
                })?);
                self.expect(Tok::RParen, "')'")?;
            } else {
                break;
            }
        }
        Ok(SelectItem::Wildcard {
            table,
            exclude,
            replace,
        })
    }

    fn parse_group_by(&mut self) -> Result<GroupByClause, SqlError> {
        if self.eat_kw("all") {
            return Ok(GroupByClause::All);
        }
        Ok(GroupByClause::Items(self.parse_comma_list(|p| {
            if p.eat_kw("rollup") {
                Ok(GroupByItem::Rollup(p.parse_expr_parens_list()?))
            } else if p.eat_kw("cube") {
                Ok(GroupByItem::Cube(p.parse_expr_parens_list()?))
            } else if p.is_kw("grouping") && p.peek_is_kw(1, "sets") {
                p.bump();
                p.bump();
                p.expect(Tok::LParen, "'('")?;
                let sets = p.parse_comma_list(|q| {
                    if q.cur().kind == Tok::LParen {
                        q.parse_expr_parens_list()
                    } else {
                        Ok(vec![q.parse_expr(0)?])
                    }
                })?;
                p.expect(Tok::RParen, "')'")?;
                Ok(GroupByItem::GroupingSets(sets))
            } else {
                Ok(GroupByItem::Expr(p.parse_expr(0)?))
            }
        })?))
    }

    fn parse_order_by(&mut self) -> Result<Vec<OrderByItem>, SqlError> {
        self.expect_kw("order")?;
        self.expect_kw("by")?;
        self.parse_comma_list(|p| {
            let expr = p.parse_expr(0)?;
            let descending = if p.eat_kw("desc") {
                true
            } else {
                let _ = p.eat_kw("asc");
                false
            };
            let nulls_first = if p.eat_kw("nulls") {
                if p.eat_kw("first") {
                    Some(true)
                } else if p.eat_kw("last") {
                    Some(false)
                } else {
                    return Err(p.err_here("expected FIRST or LAST after NULLS"));
                }
            } else {
                None
            };
            Ok(OrderByItem {
                expr,
                descending,
                nulls_first,
            })
        })
    }

    fn parse_limit_offset(&mut self) -> Result<(Option<usize>, usize), SqlError> {
        let (mut limit, mut offset) = (None, 0usize);
        loop {
            if self.eat_kw("limit") {
                if self.eat_kw("all") {
                    limit = None;
                } else if let Tok::Int(n) = self.cur().kind
                    && n >= 0
                {
                    self.pos += 1;
                    limit = Some(n as usize);
                } else {
                    return Err(self.err_here("expected non-negative integer after LIMIT"));
                }
            } else if self.eat_kw("offset") {
                if let Tok::Int(n) = self.cur().kind
                    && n >= 0
                {
                    self.pos += 1;
                    offset = n as usize;
                    let _ = self.eat_kw("rows") || self.eat_kw("row");
                } else {
                    return Err(self.err_here("expected non-negative integer after OFFSET"));
                }
            } else {
                break;
            }
        }
        Ok((limit, offset))
    }

    // ========================================================================
    // FROM, JOIN, PIVOT, UNPIVOT
    // ========================================================================

    fn parse_from_clause(&mut self) -> Result<TableRef, SqlError> {
        let mut left = self.parse_join_chain()?;
        while self.eat(Tok::Comma) {
            let offset = self.offset();
            let right = self.parse_join_chain()?;
            left = TableRef::Join {
                left: Box::new(left),
                right: Box::new(right),
                kind: JoinKind::Inner,
                natural: false,
                cross: true,
                on: None,
                using: Vec::new(),
                offset,
            };
        }
        Ok(left)
    }

    fn parse_join_chain(&mut self) -> Result<TableRef, SqlError> {
        let mut left = self.parse_table_factor()?;
        loop {
            let offset = self.offset();
            let natural = self.eat_kw("natural");
            let (kind, cross) = if self.eat_kw("cross") {
                self.expect_kw("join")?;
                (JoinKind::Inner, true)
            } else if self.eat_kw("inner") {
                self.expect_kw("join")?;
                (JoinKind::Inner, false)
            } else if self.eat_kw("left") {
                let k = if self.eat_kw("semi") {
                    JoinKind::Semi
                } else if self.eat_kw("anti") {
                    JoinKind::Anti
                } else {
                    let _ = self.eat_kw("outer");
                    JoinKind::Left
                };
                self.expect_kw("join")?;
                (k, false)
            } else if self.eat_kw("right") {
                let _ = self.eat_kw("outer");
                self.expect_kw("join")?;
                (JoinKind::Right, false)
            } else if self.eat_kw("full") {
                let _ = self.eat_kw("outer");
                self.expect_kw("join")?;
                (JoinKind::Full, false)
            } else if self.eat_kw("semi") {
                self.expect_kw("join")?;
                (JoinKind::Semi, false)
            } else if self.eat_kw("anti") {
                self.expect_kw("join")?;
                (JoinKind::Anti, false)
            } else if self.eat_kw("join") {
                (JoinKind::Inner, false)
            } else {
                if natural {
                    return Err(self.err_here("expected JOIN after NATURAL"));
                }
                break;
            };
            let right = self.parse_table_factor()?;
            let on = if self.eat_kw("on") {
                Some(self.parse_expr(0)?)
            } else {
                None
            };
            let using = if on.is_none() && self.eat_kw("using") {
                self.parse_paren_idents()?
            } else {
                Vec::new()
            };
            left = TableRef::Join {
                left: Box::new(left),
                right: Box::new(right),
                kind,
                natural,
                cross,
                on,
                using,
                offset,
            };
        }
        Ok(left)
    }

    fn parse_table_factor(&mut self) -> Result<TableRef, SqlError> {
        self.enter()?;
        let res = self.parse_table_factor_inner();
        self.leave();
        res
    }

    fn parse_table_factor_inner(&mut self) -> Result<TableRef, SqlError> {
        let offset = self.offset();
        let lateral = self.eat_kw("lateral");
        if self.eat_kw("unnest") {
            self.expect(Tok::LParen, "'('")?;
            let expr = self.parse_expr(0)?;
            self.expect(Tok::RParen, "')'")?;
            let with_ordinality = self.is_kw("with") && self.peek_is_kw(1, "ordinality");
            if with_ordinality {
                self.bump();
                self.bump();
            }
            let (alias, col_aliases) = self.parse_optional_table_alias()?;
            return Ok(TableRef::Unnest {
                expr,
                with_ordinality,
                alias,
                col_aliases,
                offset,
            });
        }
        if let Tok::Embed { lang, body } = &self.cur().kind {
            let (lang, body) = (lang.clone(), body.clone());
            self.pos += 1;
            return Ok(TableRef::Embed {
                lang,
                body,
                alias: self.parse_optional_alias()?,
            });
        }
        if self.is_kw("pivot") {
            let stmt = Box::new(self.parse_pivot()?);
            return Ok(TableRef::Pivot {
                stmt,
                alias: self.parse_optional_alias()?,
            });
        }
        if self.is_kw("unpivot") {
            let stmt = Box::new(self.parse_unpivot()?);
            return Ok(TableRef::Unpivot {
                stmt,
                alias: self.parse_optional_alias()?,
            });
        }
        if self.eat(Tok::LParen) {
            if self.eat_kw("values") {
                let rows = self.parse_comma_list(Self::parse_expr_parens_list)?;
                self.expect(Tok::RParen, "')'")?;
                let (alias, col_aliases) = self.parse_optional_table_alias()?;
                return Ok(TableRef::Values {
                    rows,
                    alias,
                    col_aliases,
                });
            }
            let query = Box::new(self.parse_stmt()?);
            self.expect(Tok::RParen, "')'")?;
            let (alias, col_aliases) = self.parse_optional_table_alias()?;
            return Ok(TableRef::Subquery {
                query,
                alias,
                col_aliases,
                lateral,
            });
        }
        if lateral {
            return Err(self.err_here("expected subquery or UNNEST after LATERAL"));
        }
        if let Tok::Str(s) = &self.cur().kind {
            let name = s.clone();
            self.pos += 1;
            return Ok(TableRef::Table {
                name,
                path: Vec::new(),
                alias: self.parse_optional_alias()?,
                offset,
            });
        }
        if let Tok::Param(p) = &self.cur().kind {
            let name = alloc::format!("${p}");
            self.pos += 1;
            return Ok(TableRef::Table {
                name,
                path: Vec::new(),
                alias: self.parse_optional_alias()?,
                offset,
            });
        }
        let (name, _) = self.parse_ident()?;
        let mut path = Vec::new();
        while self.eat(Tok::Dot) {
            path.push(self.parse_ident()?.0);
        }
        Ok(TableRef::Table {
            name,
            path,
            alias: self.parse_optional_alias()?,
            offset,
        })
    }

    fn parse_pivot(&mut self) -> Result<PivotStmt, SqlError> {
        self.enter()?;
        let res = self.parse_pivot_inner();
        self.leave();
        res
    }

    fn parse_pivot_inner(&mut self) -> Result<PivotStmt, SqlError> {
        let offset = self.offset();
        self.expect_kw("pivot")?;
        let input = self.parse_table_factor()?;
        self.expect_kw("on")?;
        let on_expr = self.parse_expr(31)?;
        let in_values = if self.eat_kw("in") {
            self.expect(Tok::LParen, "'('")?;
            if self.eat(Tok::RParen) {
                Vec::new()
            } else {
                let v = self.parse_comma_list(Self::parse_literal_value)?;
                self.expect(Tok::RParen, "')'")?;
                v
            }
        } else {
            Vec::new()
        };
        self.expect_kw("using")?;
        let aggs = self.parse_comma_list(|p| {
            let e = p.parse_expr(0)?;
            Ok((e, p.parse_optional_alias()?))
        })?;
        let group_by = if self.eat_kw("group") {
            self.expect_kw("by")?;
            self.parse_comma_list(|p| p.parse_expr(0))?
        } else {
            Vec::new()
        };
        Ok(PivotStmt {
            input,
            on_expr,
            in_values,
            aggs,
            group_by,
            offset,
        })
    }

    fn parse_unpivot(&mut self) -> Result<UnpivotStmt, SqlError> {
        self.enter()?;
        let res = self.parse_unpivot_inner();
        self.leave();
        res
    }

    fn parse_unpivot_inner(&mut self) -> Result<UnpivotStmt, SqlError> {
        let offset = self.offset();
        self.expect_kw("unpivot")?;
        let input = self.parse_table_factor()?;
        self.expect_kw("on")?;
        let on_cols = self.parse_comma_list(|p| Ok(p.parse_ident()?.0))?;
        self.expect_kw("into")?;
        self.expect_kw("name")?;
        let (name_col, _) = self.parse_ident()?;
        self.expect_kw("value")?;
        let (value_col, _) = self.parse_ident()?;
        let include_nulls = if self.eat_kw("include") {
            self.expect_kw("nulls")?;
            true
        } else {
            false
        };
        Ok(UnpivotStmt {
            input,
            on_cols,
            name_col,
            value_col,
            include_nulls,
            offset,
        })
    }

    fn parse_literal_value(&mut self) -> Result<ScalarValue, SqlError> {
        let v = match &self.cur().kind {
            Tok::Str(s) => ScalarValue::Utf8(s.clone()),
            Tok::Int(n) => ScalarValue::Int64(*n),
            Tok::BigInt(u) => ScalarValue::Float64(*u as f64),
            Tok::Float(f) => ScalarValue::Float64(*f),
            Tok::Minus => {
                self.pos += 1;
                return match self.cur().kind {
                    Tok::Int(n) => {
                        self.pos += 1;
                        Ok(ScalarValue::Int64(-n))
                    }
                    Tok::BigInt(u) if u == (i64::MIN as u64) => {
                        self.pos += 1;
                        Ok(ScalarValue::Int64(i64::MIN))
                    }
                    Tok::BigInt(u) => {
                        self.pos += 1;
                        Ok(ScalarValue::Float64(-(u as f64)))
                    }
                    Tok::Float(f) => {
                        self.pos += 1;
                        Ok(ScalarValue::Float64(-f))
                    }
                    _ => Err(self.err_here("expected numeric literal after '-'")),
                };
            }
            Tok::Ident(s) if s.eq_ignore_ascii_case("true") => ScalarValue::Bool(true),
            Tok::Ident(s) if s.eq_ignore_ascii_case("false") => ScalarValue::Bool(false),
            Tok::Ident(s) if s.eq_ignore_ascii_case("null") => ScalarValue::Null,
            _ => return Err(self.err_here("expected constant literal")),
        };
        self.pos += 1;
        Ok(v)
    }

    // ========================================================================
    // Pratt Expression Parser
    // ========================================================================

    fn parse_expr(&mut self, min_bp: u8) -> Result<SqlExpr, SqlError> {
        self.enter()?;
        let res = self.parse_expr_inner(min_bp);
        self.leave();
        res
    }

    fn parse_expr_inner(&mut self, min_bp: u8) -> Result<SqlExpr, SqlError> {
        let mut lhs = self.parse_prefix()?;
        loop {
            let off = self.offset();
            if self.cur().kind == Tok::DoubleColon && 90 >= min_bp {
                self.pos += 1;
                let to = self.parse_sql_type()?;
                lhs = expr(
                    off,
                    ExprKind::Cast {
                        arg: Box::new(lhs),
                        to,
                        try_cast: false,
                    },
                );
                continue;
            }
            if self.is_kw("is") && 30 >= min_bp {
                self.pos += 1;
                let negated = self.eat_kw("not");
                lhs = if self.eat_kw("null") {
                    expr(
                        off,
                        ExprKind::Unary {
                            op: if negated {
                                UnaryOp::IsNotNull
                            } else {
                                UnaryOp::IsNull
                            },
                            arg: Box::new(lhs),
                        },
                    )
                } else if self.eat_kw("distinct") {
                    self.expect_kw("from")?;
                    expr(
                        off,
                        ExprKind::IsDistinctFrom {
                            lhs: Box::new(lhs),
                            rhs: Box::new(self.parse_expr(31)?),
                            negated,
                        },
                    )
                } else if self.is_kw("true") || self.is_kw("false") {
                    let b = self.eat_kw("true");
                    if !b {
                        self.bump();
                    }
                    expr(
                        off,
                        ExprKind::IsDistinctFrom {
                            lhs: Box::new(lhs),
                            rhs: Box::new(expr(off, ExprKind::Lit(ScalarValue::Bool(b)))),
                            negated: !negated,
                        },
                    )
                } else {
                    return Err(
                        self.err_here("expected NULL, DISTINCT FROM, TRUE, or FALSE after IS")
                    );
                };
                continue;
            }
            let pred_kw = if self.is_kw("not") { 1 } else { 0 };
            if 30 >= min_bp
                && (self.peek_is_kw(pred_kw, "between")
                    || self.peek_is_kw(pred_kw, "in")
                    || self.peek_is_kw(pred_kw, "like")
                    || self.peek_is_kw(pred_kw, "ilike")
                    || self.peek_is_kw(pred_kw, "similar"))
            {
                let negated = self.eat_kw("not");
                if self.eat_kw("between") {
                    let lo = self.parse_expr(31)?;
                    self.expect_kw("and")?;
                    let hi = self.parse_expr(31)?;
                    lhs = expr(
                        off,
                        ExprKind::Between {
                            arg: Box::new(lhs),
                            lo: Box::new(lo),
                            hi: Box::new(hi),
                            negated,
                        },
                    );
                } else if self.eat_kw("in") {
                    self.expect(Tok::LParen, "'('")?;
                    if self.is_kw("select") || self.is_kw("with") || self.is_kw("values") {
                        let query = Box::new(self.parse_stmt()?);
                        self.expect(Tok::RParen, "')'")?;
                        lhs = expr(
                            off,
                            ExprKind::InSubquery {
                                arg: Box::new(lhs),
                                query,
                                negated,
                            },
                        );
                    } else {
                        let list = if self.eat(Tok::RParen) {
                            Vec::new()
                        } else {
                            let v = self.parse_comma_list(|p| p.parse_expr(0))?;
                            self.expect(Tok::RParen, "')'")?;
                            v
                        };
                        lhs = expr(
                            off,
                            ExprKind::InList {
                                arg: Box::new(lhs),
                                list,
                                negated,
                            },
                        );
                    }
                } else if self.is_kw("like") || self.is_kw("ilike") {
                    let ilike = self.eat_kw("ilike");
                    if !ilike {
                        self.bump();
                    }
                    let pattern = Box::new(self.parse_expr(31)?);
                    let escape = if self.eat_kw("escape") {
                        Some(Box::new(self.parse_expr(31)?))
                    } else {
                        None
                    };
                    lhs = expr(
                        off,
                        ExprKind::Like {
                            arg: Box::new(lhs),
                            pattern,
                            escape,
                            ilike,
                            negated,
                        },
                    );
                } else {
                    self.expect_kw("similar")?;
                    self.expect_kw("to")?;
                    let pattern = Box::new(self.parse_expr(31)?);
                    let escape = if self.eat_kw("escape") {
                        Some(Box::new(self.parse_expr(31)?))
                    } else {
                        None
                    };
                    lhs = expr(
                        off,
                        ExprKind::SimilarTo {
                            arg: Box::new(lhs),
                            pattern,
                            escape,
                            negated,
                        },
                    );
                }
                continue;
            }
            let Some((l_bp, r_bp, op_kind)) = self.peek_infix_op() else {
                break;
            };
            if l_bp < min_bp {
                break;
            }
            self.pos += 1;
            if let InfixOp::Bin(cmp) = op_kind
                && cmp.to_cmp_op().is_some()
                && (self.is_kw("any") || self.is_kw("some") || self.is_kw("all"))
            {
                let all = self.eat_kw("all");
                if !all {
                    self.bump();
                }
                self.expect(Tok::LParen, "'('")?;
                let query = Box::new(self.parse_stmt()?);
                self.expect(Tok::RParen, "')'")?;
                lhs = expr(
                    off,
                    ExprKind::Quantified {
                        lhs: Box::new(lhs),
                        op: cmp,
                        all,
                        query,
                    },
                );
                continue;
            }
            let rhs = Box::new(self.parse_expr(r_bp)?);
            lhs = expr(
                off,
                match op_kind {
                    InfixOp::Bin(op) => ExprKind::Binary {
                        op,
                        lhs: Box::new(lhs),
                        rhs,
                    },
                    InfixOp::Concat => ExprKind::Concat(Box::new(lhs), rhs),
                },
            );
        }
        Ok(lhs)
    }

    fn peek_infix_op(&self) -> Option<(u8, u8, InfixOp)> {
        use BinaryOp::*;
        Some(match &self.cur().kind {
            Tok::Ident(s) if s.eq_ignore_ascii_case("or") => (10, 11, InfixOp::Bin(Or)),
            Tok::Ident(s) if s.eq_ignore_ascii_case("and") => (20, 21, InfixOp::Bin(And)),
            Tok::Eq => (30, 31, InfixOp::Bin(Eq)),
            Tok::Ne => (30, 31, InfixOp::Bin(Ne)),
            Tok::Lt => (30, 31, InfixOp::Bin(Lt)),
            Tok::Le => (30, 31, InfixOp::Bin(Le)),
            Tok::Gt => (30, 31, InfixOp::Bin(Gt)),
            Tok::Ge => (30, 31, InfixOp::Bin(Ge)),
            Tok::Concat => (45, 46, InfixOp::Concat),
            Tok::Plus => (50, 51, InfixOp::Bin(Add)),
            Tok::Minus => (50, 51, InfixOp::Bin(Sub)),
            Tok::Star => (60, 61, InfixOp::Bin(Mul)),
            Tok::Slash => (60, 61, InfixOp::Bin(Div)),
            Tok::Percent => (60, 61, InfixOp::Bin(Mod)),
            _ => return None,
        })
    }

    fn parse_prefix(&mut self) -> Result<SqlExpr, SqlError> {
        let off = self.offset();
        if self.eat(Tok::Minus) {
            if let Tok::BigInt(u) = self.cur().kind
                && u == (i64::MIN as u64)
            {
                self.pos += 1;
                return Ok(expr(off, ExprKind::Lit(ScalarValue::Int64(i64::MIN))));
            }
            return Ok(expr(
                off,
                ExprKind::Unary {
                    op: UnaryOp::Neg,
                    arg: Box::new(self.parse_expr(70)?),
                },
            ));
        }
        if self.eat(Tok::Plus) {
            return self.parse_expr(70);
        }
        if (self.is_kw("not") && self.peek_is_kw(1, "exists")) || self.is_kw("exists") {
            let negated = self.eat_kw("not");
            self.expect_kw("exists")?;
            self.expect(Tok::LParen, "'('")?;
            let query = Box::new(self.parse_stmt()?);
            self.expect(Tok::RParen, "')'")?;
            return Ok(expr(off, ExprKind::Exists { negated, query }));
        }
        if self.eat_kw("not") {
            return Ok(expr(
                off,
                ExprKind::Unary {
                    op: UnaryOp::Not,
                    arg: Box::new(self.parse_expr(25)?),
                },
            ));
        }
        if self.eat_kw("case") {
            return self.parse_case(off);
        }
        if (self.is_kw("cast") || self.is_kw("try_cast")) && self.peek(1).kind == Tok::LParen {
            let try_cast = self.eat_kw("try_cast");
            if !try_cast {
                self.bump();
            }
            self.expect(Tok::LParen, "'('")?;
            let arg = Box::new(self.parse_expr(0)?);
            self.expect_kw("as")?;
            let to = self.parse_sql_type()?;
            self.expect(Tok::RParen, "')'")?;
            return Ok(expr(off, ExprKind::Cast { arg, to, try_cast }));
        }
        if self.is_kw("extract") && self.peek(1).kind == Tok::LParen {
            self.bump();
            self.bump();
            let (field, _) = self.parse_ident()?;
            self.expect_kw("from")?;
            let arg = Box::new(self.parse_expr(0)?);
            self.expect(Tok::RParen, "')'")?;
            return Ok(expr(off, ExprKind::Extract { field, arg }));
        }
        if self.eat_kw("interval") {
            return Ok(expr(off, ExprKind::Interval(self.parse_interval_lit()?)));
        }
        if (self.is_kw("date") || self.is_kw("timestamp"))
            && matches!(self.peek(1).kind, Tok::Str(_))
        {
            let to = if self.eat_kw("date") {
                LogicalType::Date32
            } else {
                self.bump();
                LogicalType::Timestamp64 {
                    unit: TimeUnit::Microsecond,
                    tz_id: 0,
                }
            };
            let Tok::Str(s) = self.bump().kind.clone() else {
                unreachable!()
            };
            return Ok(expr(
                off,
                ExprKind::Cast {
                    arg: Box::new(expr(off, ExprKind::Lit(ScalarValue::Utf8(s)))),
                    to,
                    try_cast: false,
                },
            ));
        }
        let is_list = if self.eat(Tok::LBracket) {
            true
        } else if self.is_kw("array") && self.peek(1).kind == Tok::LBracket {
            self.pos += 2;
            true
        } else {
            false
        };
        if is_list {
            let items = if self.eat(Tok::RBracket) {
                Vec::new()
            } else {
                let v = self.parse_comma_list(|p| p.parse_expr(0))?;
                self.expect(Tok::RBracket, "']'")?;
                v
            };
            return Ok(expr(off, ExprKind::ListLit(items)));
        }
        if self.eat(Tok::LParen) {
            let e = if self.is_kw("select") || self.is_kw("with") || self.is_kw("values") {
                expr(off, ExprKind::Subquery(Box::new(self.parse_stmt()?)))
            } else {
                self.parse_expr(0)?
            };
            self.expect(Tok::RParen, "')'")?;
            return Ok(e);
        }
        match &self.cur().kind {
            Tok::Int(v) => {
                let v = *v;
                self.pos += 1;
                Ok(expr(off, ExprKind::Lit(ScalarValue::Int64(v))))
            }
            Tok::BigInt(u) => {
                let u = *u;
                self.pos += 1;
                Ok(expr(off, ExprKind::Lit(ScalarValue::Float64(u as f64))))
            }
            Tok::Float(v) => {
                let v = *v;
                self.pos += 1;
                Ok(expr(off, ExprKind::Lit(ScalarValue::Float64(v))))
            }
            Tok::Str(s) => {
                let s = s.clone();
                self.pos += 1;
                Ok(expr(off, ExprKind::Lit(ScalarValue::Utf8(s))))
            }
            Tok::Param(n) => {
                let n = n.clone();
                self.pos += 1;
                Ok(expr(off, ExprKind::Param(n)))
            }
            Tok::Embed { lang, body } => {
                let (l, b) = (lang.clone(), body.clone());
                self.pos += 1;
                Ok(expr(off, ExprKind::Embed { lang: l, body: b }))
            }
            Tok::Ident(s) if s.eq_ignore_ascii_case("true") => {
                self.pos += 1;
                Ok(expr(off, ExprKind::Lit(ScalarValue::Bool(true))))
            }
            Tok::Ident(s) if s.eq_ignore_ascii_case("false") => {
                self.pos += 1;
                Ok(expr(off, ExprKind::Lit(ScalarValue::Bool(false))))
            }
            Tok::Ident(s) if s.eq_ignore_ascii_case("null") => {
                self.pos += 1;
                Ok(expr(off, ExprKind::Lit(ScalarValue::Null)))
            }
            Tok::Ident(_) | Tok::QuotedIdent(_) => {
                let (name, quoted) = self.parse_ident()?;
                if !quoted && self.eat(Tok::LParen) {
                    return self.parse_call_tail(name, off);
                }
                if self.cur().kind == Tok::Dot {
                    let mut parts = vec![(name, quoted)];
                    while self.eat(Tok::Dot) {
                        parts.push(self.parse_ident()?);
                    }
                    return Ok(expr(off, ExprKind::CompoundIdent(parts)));
                }
                Ok(expr(off, ExprKind::Ident { name, quoted }))
            }
            _ => Err(self.err_here("expected expression")),
        }
    }

    fn parse_case(&mut self, off: usize) -> Result<SqlExpr, SqlError> {
        let operand = if self.is_kw("when") {
            None
        } else {
            Some(Box::new(self.parse_expr(0)?))
        };
        let mut when_then = Vec::new();
        while self.eat_kw("when") {
            let c = self.parse_expr(0)?;
            self.expect_kw("then")?;
            when_then.push((c, self.parse_expr(0)?));
        }
        if when_then.is_empty() {
            return Err(self.err_here("CASE requires at least one WHEN branch"));
        }
        let else_expr = if self.eat_kw("else") {
            Some(Box::new(self.parse_expr(0)?))
        } else {
            None
        };
        self.expect_kw("end")?;
        Ok(expr(
            off,
            ExprKind::Case {
                operand,
                when_then,
                else_expr,
            },
        ))
    }

    fn parse_opt_null_treatment(&mut self, cur: &mut NullTreatment) -> Result<(), SqlError> {
        if self.eat_kw("ignore") {
            self.expect_kw("nulls")?;
            *cur = NullTreatment::IgnoreNulls;
        } else if self.eat_kw("respect") {
            self.expect_kw("nulls")?;
            *cur = NullTreatment::RespectNulls;
        }
        Ok(())
    }

    fn parse_call_tail(&mut self, name: String, off: usize) -> Result<SqlExpr, SqlError> {
        let (mut star, mut distinct, mut args) = (false, false, Vec::new());
        let mut null_treatment = NullTreatment::RespectNulls;
        if !self.eat(Tok::RParen) {
            if self.eat(Tok::Star) {
                star = true;
            } else {
                distinct = self.eat_kw("distinct");
                args = self.parse_comma_list(|p| p.parse_expr(0))?;
            }
            self.parse_opt_null_treatment(&mut null_treatment)?;
            self.expect(Tok::RParen, "')'")?;
        }
        self.parse_opt_null_treatment(&mut null_treatment)?;
        let filter = if self.eat_kw("filter") {
            self.expect(Tok::LParen, "'('")?;
            self.expect_kw("where")?;
            let f = self.parse_expr(0)?;
            self.expect(Tok::RParen, "')'")?;
            Some(Box::new(f))
        } else {
            None
        };
        let over = if self.eat_kw("over") {
            Some(if self.cur().kind == Tok::LParen {
                self.parse_window_spec_parens()?
            } else {
                WindowClause {
                    base_name: Some(self.parse_ident()?.0),
                    ..WindowClause::default()
                }
            })
        } else {
            None
        };
        Ok(expr(
            off,
            ExprKind::Call {
                name,
                args,
                star,
                distinct,
                null_treatment,
                filter,
                over,
            },
        ))
    }

    fn parse_window_spec_parens(&mut self) -> Result<WindowClause, SqlError> {
        self.expect(Tok::LParen, "'('")?;
        let mut clause = WindowClause::default();
        if self.eat(Tok::RParen) {
            return Ok(clause);
        }
        if matches!(self.cur().kind, Tok::Ident(_) | Tok::QuotedIdent(_))
            && !self.is_kw("partition")
            && !self.is_kw("order")
            && !self.is_kw("rows")
            && !self.is_kw("range")
            && !self.is_kw("groups")
        {
            clause.base_name = Some(self.parse_ident()?.0);
        }
        if self.eat_kw("partition") {
            self.expect_kw("by")?;
            clause.partition_by = self.parse_comma_list(|p| p.parse_expr(0))?;
        }
        if self.is_kw("order") {
            clause.order_by = self.parse_order_by()?;
        }
        if self.is_kw("rows") || self.is_kw("range") || self.is_kw("groups") {
            let kind = if self.eat_kw("rows") {
                FrameKind::Rows
            } else if self.eat_kw("range") {
                FrameKind::Range
            } else {
                self.bump();
                FrameKind::Groups
            };
            let (start, end) = if self.eat_kw("between") {
                let s = self.parse_frame_bound()?;
                self.expect_kw("and")?;
                (s, self.parse_frame_bound()?)
            } else {
                (self.parse_frame_bound()?, FrameBound::CurrentRow)
            };
            let exclude = if self.eat_kw("exclude") {
                if self.eat_kw("current") {
                    self.expect_kw("row")?;
                    FrameExclude::CurrentRow
                } else if self.eat_kw("group") {
                    FrameExclude::Group
                } else if self.eat_kw("ties") {
                    FrameExclude::Ties
                } else if self.eat_kw("no") {
                    self.expect_kw("others")?;
                    FrameExclude::NoOthers
                } else {
                    return Err(self.err_here("invalid window EXCLUDE clause"));
                }
            } else {
                FrameExclude::NoOthers
            };
            clause.frame = Some(WindowFrameAst {
                kind,
                start,
                end,
                exclude,
            });
        }
        self.expect(Tok::RParen, "')'")?;
        Ok(clause)
    }

    fn parse_frame_bound(&mut self) -> Result<FrameBound, SqlError> {
        if self.eat_kw("unbounded") {
            return if self.eat_kw("preceding") {
                Ok(FrameBound::UnboundedPreceding)
            } else if self.eat_kw("following") {
                Ok(FrameBound::UnboundedFollowing)
            } else {
                Err(self.err_here("expected PRECEDING or FOLLOWING after UNBOUNDED"))
            };
        }
        if self.eat_kw("current") {
            self.expect_kw("row")?;
            return Ok(FrameBound::CurrentRow);
        }
        if self.eat_kw("interval") {
            let iv = self.parse_interval_lit()?;
            return if self.eat_kw("preceding") {
                Ok(FrameBound::PrecedingInterval(iv))
            } else if self.eat_kw("following") {
                Ok(FrameBound::FollowingInterval(iv))
            } else {
                Err(self.err_here("expected PRECEDING or FOLLOWING after INTERVAL"))
            };
        }
        let Tok::Int(n) = self.cur().kind else {
            return Err(self.err_here("expected integer or INTERVAL frame bound"));
        };
        self.pos += 1;
        if self.eat_kw("preceding") {
            Ok(FrameBound::Preceding(n))
        } else if self.eat_kw("following") {
            Ok(FrameBound::Following(n))
        } else {
            Err(self.err_here("expected PRECEDING or FOLLOWING"))
        }
    }

    fn parse_interval_lit(&mut self) -> Result<FrameInterval, SqlError> {
        let (mut months, mut days, mut nanos) = (0i32, 0i32, 0i64);
        if let Tok::Str(s) = &self.cur().kind {
            let raw = s.clone();
            self.pos += 1;
            let toks: Vec<&str> = raw.split_whitespace().collect();
            if toks.is_empty() {
                return Err(self.err_here("empty INTERVAL literal"));
            }
            if toks.len() == 1 {
                let c: i64 = toks[0]
                    .parse()
                    .map_err(|_| self.err_here("invalid INTERVAL numeric value"))?;
                let (u, _) = self.parse_ident()?;
                add_interval_unit(&u, c, &mut months, &mut days, &mut nanos)
                    .map_err(|m| self.err_here(m))?;
            } else if !toks.len().is_multiple_of(2) {
                return Err(self.err_here("malformed INTERVAL literal"));
            } else {
                for pair in toks.chunks_exact(2) {
                    let c: i64 = pair[0]
                        .parse()
                        .map_err(|_| self.err_here("invalid INTERVAL numeric component"))?;
                    add_interval_unit(pair[1], c, &mut months, &mut days, &mut nanos)
                        .map_err(|m| self.err_here(m))?;
                }
            }
            return Ok(FrameInterval::new(months, days, nanos));
        }
        let sign = if self.eat(Tok::Minus) { -1i64 } else { 1 };
        let Tok::Int(n) = self.cur().kind else {
            return Err(self.err_here("expected string or integer after INTERVAL"));
        };
        self.pos += 1;
        let (unit, _) = self.parse_ident()?;
        add_interval_unit(&unit, n * sign, &mut months, &mut days, &mut nanos)
            .map_err(|m| self.err_here(m))?;
        Ok(FrameInterval::new(months, days, nanos))
    }

    fn parse_sql_type(&mut self) -> Result<LogicalType, SqlError> {
        let (name, _) = self.parse_ident()?;
        Ok(match name.to_ascii_lowercase().as_str() {
            "bool" | "boolean" => LogicalType::Bool,
            "int" | "int4" | "integer" | "signed" => LogicalType::Int32,
            "bigint" | "int8" | "long" => LogicalType::Int64,
            "ubigint" | "uint64" | "uint8" => LogicalType::UInt64,
            "float" | "float4" | "float8" | "double" | "real" => {
                let _ = self.eat_kw("precision");
                LogicalType::Float64
            }
            "varchar" | "text" | "string" | "char" | "character" => {
                let _ = self.eat_kw("varying");
                if self.eat(Tok::LParen) {
                    let _ = self.bump();
                    let _ = self.eat(Tok::RParen);
                }
                LogicalType::Utf8
            }
            "blob" | "bytea" | "binary" | "varbinary" => LogicalType::Binary,
            "date" => LogicalType::Date32,
            "timestamp" | "datetime" => {
                let _ = self.eat_kw("with") || self.eat_kw("without");
                let _ = self.eat_kw("time");
                let _ = self.eat_kw("zone");
                LogicalType::Timestamp64 {
                    unit: TimeUnit::Microsecond,
                    tz_id: 0,
                }
            }
            "decimal" | "numeric" => {
                let (mut p, mut s) = (18u8, 0i8);
                if self.eat(Tok::LParen) {
                    if let Tok::Int(pv) = self.cur().kind {
                        p = pv.clamp(1, 38) as u8;
                        self.pos += 1;
                    }
                    if self.eat(Tok::Comma)
                        && let Tok::Int(sv) = self.cur().kind
                    {
                        s = sv.clamp(-38, 38) as i8;
                        self.pos += 1;
                    }
                    self.expect(Tok::RParen, "')'")?;
                }
                LogicalType::Decimal {
                    precision: p,
                    scale: s,
                }
            }
            "hugeint" | "int128" => LogicalType::Decimal {
                precision: 38,
                scale: 0,
            },
            "json" | "variant" | "any" => LogicalType::Variant,
            _ => return Err(self.err_here(alloc::format!("unknown SQL type '{name}'"))),
        })
    }
}

#[derive(Clone, Copy)]
enum InfixOp {
    Bin(BinaryOp),
    Concat,
}

fn clamp_i32(v: i64) -> i32 {
    v.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
}

fn add_interval_unit(
    unit: &str,
    count: i64,
    months: &mut i32,
    days: &mut i32,
    nanos: &mut i64,
) -> Result<(), &'static str> {
    match unit.to_ascii_lowercase().as_str() {
        "year" | "years" | "y" => {
            *months = months.saturating_add(clamp_i32(count.saturating_mul(12)))
        }
        "quarter" | "quarters" => {
            *months = months.saturating_add(clamp_i32(count.saturating_mul(3)))
        }
        "month" | "months" | "mon" => *months = months.saturating_add(clamp_i32(count)),
        "week" | "weeks" | "w" => *days = days.saturating_add(clamp_i32(count.saturating_mul(7))),
        "day" | "days" | "d" => *days = days.saturating_add(clamp_i32(count)),
        "hour" | "hours" | "h" => {
            *nanos = nanos.saturating_add(count.saturating_mul(3_600_000_000_000));
        }
        "minute" | "minutes" | "min" | "m" => {
            *nanos = nanos.saturating_add(count.saturating_mul(60_000_000_000));
        }
        "second" | "seconds" | "sec" | "s" => {
            *nanos = nanos.saturating_add(count.saturating_mul(1_000_000_000));
        }
        "millisecond" | "milliseconds" | "ms" => {
            *nanos = nanos.saturating_add(count.saturating_mul(1_000_000));
        }
        "microsecond" | "microseconds" | "us" => {
            *nanos = nanos.saturating_add(count.saturating_mul(1_000));
        }
        "nanosecond" | "nanoseconds" | "ns" => *nanos = nanos.saturating_add(count),
        _ => return Err("unknown INTERVAL unit"),
    }
    Ok(())
}
