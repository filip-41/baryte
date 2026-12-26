//! SQL statement, query, `FROM`/`JOIN`, `GROUP BY`, `ORDER BY`, `PIVOT`, and `UNPIVOT` parsing.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::ir::{JoinKind, SetOpKind};
use crate::model::columnar::ScalarValue;

use super::super::SqlError;
use super::super::ast::*;
use super::super::lex::Tok;
use super::Parser;

impl<'a> Parser<'a> {
    pub(super) fn parse_stmt(&mut self) -> Result<Stmt, SqlError> {
        self.enter_stmt()?;
        let res = self.parse_stmt_inner();
        self.leave_stmt();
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

    fn eat_set_all(&mut self) -> bool {
        if self.eat_kw("all") {
            true
        } else {
            let _ = self.eat_kw("distinct");
            false
        }
    }

    fn parse_set_op(&mut self) -> Result<Stmt, SqlError> {
        let (mut left, mut last_paren) = self.parse_intersect_op()?;
        let mut is_set_op = matches!(left, Stmt::SetOp { .. });
        let mut chain_steps = 0usize;
        while self.is_kw("union") || self.is_kw("except") {
            chain_steps += 1;
            self.check_chain_depth(chain_steps, self.offset())?;
            let kind = if self.eat_kw("union") {
                SetOpKind::Union
            } else {
                self.expect_kw("except")?;
                SetOpKind::Except
            };
            let all = self.eat_set_all();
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
        let mut chain_steps = 0usize;
        while self.eat_kw("intersect") {
            chain_steps += 1;
            self.check_chain_depth(chain_steps, self.offset())?;
            let all = self.eat_set_all();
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
                replace.extend(self.parse_paren_list(|p| {
                    let e = p.parse_expr(0)?;
                    p.expect_kw("as")?;
                    Ok((e, p.parse_ident()?.0))
                })?);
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
                let sets = p.parse_paren_list(|q| {
                    if q.cur().kind == Tok::LParen {
                        q.parse_expr_parens_list()
                    } else {
                        Ok(vec![q.parse_expr(0)?])
                    }
                })?;
                Ok(GroupByItem::GroupingSets(sets))
            } else {
                Ok(GroupByItem::Expr(p.parse_expr(0)?))
            }
        })?))
    }

    pub(super) fn parse_order_by(&mut self) -> Result<Vec<OrderByItem>, SqlError> {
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
                    let lim = usize::try_from(n)
                        .map_err(|_| self.err_here("LIMIT value out of range"))?;
                    self.pos += 1;
                    limit = Some(lim);
                } else {
                    return Err(self.err_here("expected non-negative integer after LIMIT"));
                }
            } else if self.eat_kw("offset") {
                if let Tok::Int(n) = self.cur().kind
                    && n >= 0
                {
                    let off = usize::try_from(n)
                        .map_err(|_| self.err_here("OFFSET value out of range"))?;
                    self.pos += 1;
                    offset = off;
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

    fn parse_from_clause(&mut self) -> Result<TableRef, SqlError> {
        let mut left = self.parse_join_chain()?;
        let mut chain_steps = 0usize;
        while self.eat(Tok::Comma) {
            let offset = self.offset();
            chain_steps += 1;
            self.check_chain_depth(chain_steps, offset)?;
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
        let mut chain_steps = 0usize;
        loop {
            let offset = self.offset();
            let natural = self.eat_kw("natural");
            let (kind, cross) = if self.eat_kw("join") {
                (JoinKind::Inner, false)
            } else {
                let res = if self.eat_kw("cross") {
                    Some((JoinKind::Inner, true))
                } else if self.eat_kw("inner") {
                    Some((JoinKind::Inner, false))
                } else if self.eat_kw("left") {
                    let k = if self.eat_kw("semi") {
                        JoinKind::Semi
                    } else if self.eat_kw("anti") {
                        JoinKind::Anti
                    } else {
                        let _ = self.eat_kw("outer");
                        JoinKind::Left
                    };
                    Some((k, false))
                } else if self.eat_kw("right") {
                    let _ = self.eat_kw("outer");
                    Some((JoinKind::Right, false))
                } else if self.eat_kw("full") {
                    let _ = self.eat_kw("outer");
                    Some((JoinKind::Full, false))
                } else if self.eat_kw("semi") {
                    Some((JoinKind::Semi, false))
                } else if self.eat_kw("anti") {
                    Some((JoinKind::Anti, false))
                } else {
                    None
                };
                match res {
                    Some(pair) => {
                        self.expect_kw("join")?;
                        pair
                    }
                    None if natural => return Err(self.err_here("expected JOIN after NATURAL")),
                    None => break,
                }
            };
            chain_steps += 1;
            self.check_chain_depth(chain_steps, offset)?;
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
        if let Tok::Embed { lang, body, target } = &self.cur().kind {
            let (lang, body, target_raw) = (lang.clone(), body.clone(), target.clone());
            self.pos += 1;
            let target = match target_raw {
                Some((sql_src, toff)) => {
                    let toks = super::super::lex::tokenize(&sql_src).map_err(|mut e| {
                        e.offset = e.offset.saturating_add(toff);
                        e
                    })?;
                    let rem = self.max_depth.saturating_sub(self.depth);
                    let stmt = super::parse_statement(&toks, rem).map_err(|mut e| {
                        e.offset = e.offset.saturating_add(toff);
                        e
                    })?;
                    Some(Box::new(stmt))
                }
                None => None,
            };
            return Ok(TableRef::Embed {
                lang,
                body,
                target,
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
        if let Some(name) = match &self.cur().kind {
            Tok::Str(s) => Some(s.clone()),
            Tok::Param(p) => Some(alloc::format!("${p}")),
            _ => None,
        } {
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
            self.parse_paren_list(Self::parse_literal_value)?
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
}
