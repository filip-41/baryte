//! Pratt expression parser, `CASE`, function/window calls, `INTERVAL` literals, and SQL types.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::ir::{
    BinaryOp, FrameBound, FrameExclude, FrameInterval, FrameKind, NullTreatment, UnaryOp,
};
use crate::lang::CompileErrorKind;
use crate::model::columnar::{LogicalType, ScalarValue, TimeUnit};

use super::super::SqlError;
use super::super::ast::*;
use super::super::lex::Tok;
use super::{Parser, expr};

impl<'a> Parser<'a> {
    pub(super) fn parse_expr(&mut self, min_bp: u8) -> Result<SqlExpr, SqlError> {
        self.enter()?;
        let res = self.parse_expr_inner(min_bp);
        self.leave();
        res
    }

    fn parse_expr_inner(&mut self, min_bp: u8) -> Result<SqlExpr, SqlError> {
        let mut lhs = self.parse_prefix()?;
        let mut chain_steps = 0usize;
        loop {
            let off = self.offset();
            if self.cur().kind == Tok::DoubleColon && 90 >= min_bp {
                chain_steps += 1;
                self.check_chain_depth(chain_steps, off)?;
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
                chain_steps += 1;
                self.check_chain_depth(chain_steps, off)?;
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
                chain_steps += 1;
                self.check_chain_depth(chain_steps, off)?;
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
                } else {
                    let kind = if self.eat_kw("similar") {
                        self.expect_kw("to")?;
                        PatternKind::SimilarTo
                    } else if self.eat_kw("ilike") {
                        PatternKind::ILike
                    } else {
                        self.bump();
                        PatternKind::Like
                    };
                    let pattern = Box::new(self.parse_expr(31)?);
                    let escape = if self.eat_kw("escape") {
                        Some(Box::new(self.parse_expr(31)?))
                    } else {
                        None
                    };
                    lhs = expr(
                        off,
                        ExprKind::PatternPred {
                            kind,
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
            chain_steps += 1;
            self.check_chain_depth(chain_steps, off)?;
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
        let simple = match &self.cur().kind {
            Tok::Int(v) => Some(ExprKind::Lit(ScalarValue::Int64(*v))),
            Tok::BigInt(u) => Some(ExprKind::Lit(ScalarValue::Float64(*u as f64))),
            Tok::Float(v) => Some(ExprKind::Lit(ScalarValue::Float64(*v))),
            Tok::Str(s) => Some(ExprKind::Lit(ScalarValue::Utf8(s.clone()))),
            Tok::Param(n) => Some(ExprKind::Param(n.clone())),
            Tok::Embed {
                lang,
                body,
                target: None,
            } => Some(ExprKind::Embed {
                lang: lang.clone(),
                body: body.clone(),
            }),
            Tok::Embed {
                lang,
                target: Some((_, toff)),
                ..
            } => {
                let base = lang.split(':').next().unwrap_or(lang);
                return Err(SqlError::new(
                    *toff,
                    CompileErrorKind::Syntax,
                    alloc::format!(
                        "~{base}(target){{...}} target expressions are not supported in SQL scalar expressions; use FROM ~{base}(SELECT ...){{...}}"
                    ),
                ));
            }
            Tok::Ident(s) if s.eq_ignore_ascii_case("true") => {
                Some(ExprKind::Lit(ScalarValue::Bool(true)))
            }
            Tok::Ident(s) if s.eq_ignore_ascii_case("false") => {
                Some(ExprKind::Lit(ScalarValue::Bool(false)))
            }
            Tok::Ident(s) if s.eq_ignore_ascii_case("null") => {
                Some(ExprKind::Lit(ScalarValue::Null))
            }
            _ => None,
        };
        if let Some(kind) = simple {
            self.pos += 1;
            return Ok(expr(off, kind));
        }
        match &self.cur().kind {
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

    pub(super) fn parse_window_spec_parens(&mut self) -> Result<WindowClause, SqlError> {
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
        if self.eat_kw("current") {
            self.expect_kw("row")?;
            return Ok(FrameBound::CurrentRow);
        }
        let (prec, foll) = if self.eat_kw("unbounded") {
            (
                FrameBound::UnboundedPreceding,
                FrameBound::UnboundedFollowing,
            )
        } else if self.eat_kw("interval") {
            let iv = self.parse_interval_lit()?;
            (
                FrameBound::PrecedingInterval(iv),
                FrameBound::FollowingInterval(iv),
            )
        } else if let Tok::Int(n) = self.cur().kind {
            self.pos += 1;
            (FrameBound::Preceding(n), FrameBound::Following(n))
        } else if matches!(self.cur().kind, Tok::Float(_)) {
            return Err(self.err_here("fractional float window frame bounds are not supported"));
        } else {
            return Err(self.err_here("expected integer or INTERVAL frame bound"));
        };
        if self.eat_kw("preceding") {
            Ok(prec)
        } else if self.eat_kw("following") {
            Ok(foll)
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
                for pair in toks.as_chunks::<2>().0 {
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
