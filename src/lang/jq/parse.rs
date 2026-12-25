//! Full jq 1.8.2 Pratt + recursive-descent parser with explicit recursion depth cap.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::ir::{JqBinOp, JqFormatKind};

use super::ast::*;
use super::lex::{Tok, Token, lex};
use super::{JqError, JqErrorKind};

type PResult<T> = Result<T, Box<JqError>>;

struct Parser<'a> {
    src: &'a str,
    file: &'a str,
    toks: Vec<Token>,
    pos: usize,
    depth: usize,
    max_depth: usize,
}

pub(crate) fn parse_program(
    src: &str,
    file: &str,
    max_depth: usize,
) -> Result<ParsedProgram, JqError> {
    let toks = lex(src, file, max_depth)?;
    let mut p = Parser {
        src,
        file,
        toks,
        pos: 0,
        depth: 0,
        max_depth,
    };
    let mut module_meta_json = None;
    if matches!(p.cur_kind(), Tok::Module) {
        let m_off = p.cur_offset();
        p.bump();
        let meta_expr = p.parse_object().map_err(|e| *e)?;
        module_meta_json = Some(const_expr_to_json(&meta_expr, src, file, m_off)?);
        p.expect(&Tok::Semi, "expected ';' after module header")
            .map_err(|e| *e)?;
    }
    let mut imports = Vec::new();
    while matches!(p.cur_kind(), Tok::Import | Tok::Include) {
        imports.push(p.parse_import().map_err(|e| *e)?);
    }
    // Library modules may contain only `def` declarations (no trailing main expression).
    let (body, is_library_only) = p.parse_top_defs_or_expr().map_err(|e| *e)?;
    if !matches!(p.cur_kind(), Tok::Eof) {
        return Err(*p.err_cur(JqErrorKind::Syntax, "unexpected trailing token"));
    }
    Ok(ParsedProgram {
        module_meta_json,
        imports,
        body,
        is_library_only,
    })
}

/// Parses a prelude `def` snippet (always a single `def ...;`).
pub(crate) fn parse_prelude_def(src: &str, max_depth: usize) -> Result<DefDecl, JqError> {
    let toks = lex(src, "<builtin>", max_depth)?;
    let mut p = Parser {
        src,
        file: "<builtin>",
        toks,
        pos: 0,
        depth: 0,
        max_depth,
    };
    p.parse_def_decl().map_err(|e| *e)
}

impl<'a> Parser<'a> {
    #[inline]
    fn cur(&self) -> &Token {
        &self.toks[self.pos.min(self.toks.len() - 1)]
    }

    #[inline]
    fn cur_kind(&self) -> &Tok {
        &self.cur().kind
    }

    #[inline]
    fn cur_offset(&self) -> usize {
        self.cur().offset
    }

    #[inline]
    fn peek_kind(&self, ahead: usize) -> &Tok {
        &self.toks[(self.pos + ahead).min(self.toks.len() - 1)].kind
    }

    #[inline]
    fn bump(&mut self) -> &Token {
        let i = self.pos.min(self.toks.len() - 1);
        if self.pos + 1 < self.toks.len() {
            self.pos += 1;
        }
        &self.toks[i]
    }

    #[inline]
    fn enter(&mut self) -> PResult<()> {
        self.depth += 1;
        if self.depth > self.max_depth {
            return Err(self.err_cur(
                JqErrorKind::Depth,
                "expression nesting depth limit exceeded",
            ));
        }
        Ok(())
    }

    #[inline]
    fn leave(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }

    fn err_cur(&self, kind: JqErrorKind, msg: impl Into<String>) -> Box<JqError> {
        Box::new(JqError::at(
            self.src,
            self.file,
            self.cur_offset(),
            kind,
            msg,
        ))
    }

    fn err_at(&self, off: usize, kind: JqErrorKind, msg: impl Into<String>) -> Box<JqError> {
        Box::new(JqError::at(self.src, self.file, off, kind, msg))
    }

    fn expect(&mut self, want: &Tok, msg: &str) -> PResult<usize> {
        if self.cur_kind() == want {
            let off = self.cur_offset();
            self.bump();
            Ok(off)
        } else {
            Err(self.err_cur(JqErrorKind::Syntax, msg))
        }
    }

    fn parse_import(&mut self) -> PResult<ImportDecl> {
        let off = self.cur_offset();
        let is_import = matches!(self.cur_kind(), Tok::Import);
        self.bump();
        let path = match self.cur_kind().clone() {
            Tok::Str(s) => {
                self.bump();
                s
            }
            _ => return Err(self.err_cur(JqErrorKind::Syntax, "expected module path string")),
        };
        let (alias, is_data) = if is_import {
            self.expect(&Tok::As, "expected 'as' in import statement")?;
            match self.cur_kind().clone() {
                Tok::Ident(a) => {
                    self.bump();
                    (Some(a), false)
                }
                Tok::Var(v) => {
                    self.bump();
                    (Some(v), true)
                }
                _ => {
                    return Err(self.err_cur(
                        JqErrorKind::Syntax,
                        "expected module alias identifier or $variable after 'as'",
                    ));
                }
            }
        } else {
            (None, false)
        };
        let meta = if matches!(self.cur_kind(), Tok::LBrace) {
            let meta_off = self.cur_offset();
            let e = self.parse_object()?;
            let _ = const_expr_to_json(&e, self.src, self.file, meta_off).map_err(Box::new)?;
            Some(e)
        } else {
            None
        };
        self.expect(&Tok::Semi, "expected ';' after import/include statement")?;
        Ok(ImportDecl {
            path,
            alias,
            is_data,
            meta,
            offset: off,
        })
    }

    fn parse_top_defs_or_expr(&mut self) -> PResult<(Expr, bool)> {
        if matches!(self.cur_kind(), Tok::Eof) {
            return Ok((Expr::new(self.cur_offset(), ExprKind::Identity), true));
        }
        let mut defs = Vec::new();
        while matches!(self.cur_kind(), Tok::Def) {
            defs.push(self.parse_def_decl()?);
        }
        let is_lib = matches!(self.cur_kind(), Tok::Eof);
        let mut body = if is_lib {
            Expr::new(self.cur_offset(), ExprKind::Identity)
        } else {
            self.parse_pipe_level(true)?
        };
        for decl in defs.into_iter().rev() {
            body = Expr::new(
                decl.offset,
                ExprKind::Def {
                    decl: Box::new(decl),
                    rest: Box::new(body),
                },
            );
        }
        Ok((body, is_lib))
    }

    fn parse_pipe_level(&mut self, allow_comma: bool) -> PResult<Expr> {
        self.enter()?;
        let res = if matches!(self.cur_kind(), Tok::Def | Tok::Label) {
            self.parse_pipe_def_or_label(allow_comma)
        } else {
            let lhs = match self.parse_prec(if allow_comma { PREC_COMMA } else { PREC_ALT }) {
                Ok(e) => e,
                Err(e) => {
                    self.leave();
                    return Err(e);
                }
            };
            match self.cur_kind() {
                Tok::As => self.parse_pipe_as(lhs, allow_comma),
                Tok::Pipe => {
                    let off = self.cur_offset();
                    self.bump();
                    self.parse_pipe_level(allow_comma)
                        .map(|rhs| Expr::new(off, ExprKind::Pipe(Box::new(lhs), Box::new(rhs))))
                }
                _ => Ok(lhs),
            }
        };
        self.leave();
        res
    }

    #[inline(never)]
    fn parse_pipe_def_or_label(&mut self, allow_comma: bool) -> PResult<Expr> {
        let mut defs = Vec::new();
        while matches!(self.cur_kind(), Tok::Def) {
            defs.push(self.parse_def_decl()?);
        }
        let mut expr = if matches!(self.cur_kind(), Tok::Label) {
            let off = self.cur_offset();
            self.bump();
            let name = match self.cur_kind() {
                Tok::Var(v) => {
                    let s = v.clone();
                    self.bump();
                    s
                }
                _ => return Err(self.err_cur(JqErrorKind::Syntax, "expected $label after 'label'")),
            };
            self.expect(&Tok::Pipe, "expected '|' after label $name")?;
            let body = self.parse_pipe_level(allow_comma)?;
            Expr::new(
                off,
                ExprKind::Label {
                    name,
                    body: Box::new(body),
                },
            )
        } else {
            self.parse_pipe_level(allow_comma)?
        };
        for decl in defs.into_iter().rev() {
            expr = Expr::new(
                decl.offset,
                ExprKind::Def {
                    decl: Box::new(decl),
                    rest: Box::new(expr),
                },
            );
        }
        Ok(expr)
    }

    #[inline(never)]
    fn parse_pipe_as(&mut self, lhs: Expr, allow_comma: bool) -> PResult<Expr> {
        let off = self.cur_offset();
        self.bump();
        let mut pats = vec![self.parse_pattern()?];
        while matches!(self.cur_kind(), Tok::AltPattern) {
            self.bump();
            pats.push(self.parse_pattern()?);
        }
        self.expect(&Tok::Pipe, "expected '|' after 'as' pattern")?;
        let body = self.parse_pipe_level(allow_comma)?;
        Ok(Expr::new(off, ExprKind::Bind(Box::new((lhs, pats, body)))))
    }

    fn parse_def_decl(&mut self) -> PResult<DefDecl> {
        let off = self.expect(&Tok::Def, "expected 'def'")?;
        let name = match self.cur_kind().clone() {
            Tok::Ident(s) => {
                self.bump();
                s
            }
            _ => {
                return Err(self.err_cur(JqErrorKind::Syntax, "expected function name after 'def'"));
            }
        };
        if name.contains("::") {
            return Err(self.err_at(
                off,
                JqErrorKind::Syntax,
                "function definition name cannot contain '::'",
            ));
        }
        let mut params = Vec::new();
        if matches!(self.cur_kind(), Tok::LParen) {
            self.bump();
            if !matches!(self.cur_kind(), Tok::RParen) {
                loop {
                    match self.cur_kind().clone() {
                        Tok::Ident(p) => {
                            self.bump();
                            params.push(DefParam {
                                name: p,
                                is_value: false,
                            });
                        }
                        Tok::Var(v) => {
                            self.bump();
                            params.push(DefParam {
                                name: v,
                                is_value: true,
                            });
                        }
                        _ => {
                            return Err(self.err_cur(
                                JqErrorKind::Syntax,
                                "expected parameter name in def(...)",
                            ));
                        }
                    }
                    if matches!(self.cur_kind(), Tok::Semi) {
                        self.bump();
                    } else {
                        break;
                    }
                }
            }
            self.expect(&Tok::RParen, "expected ')' after def parameters")?;
        }
        self.expect(&Tok::Colon, "expected ':' after def signature")?;
        let body = self.parse_pipe_level(true)?;
        self.expect(&Tok::Semi, "expected ';' after def body")?;
        Ok(DefDecl {
            name,
            params,
            body: Box::new(body),
            offset: off,
        })
    }

    /// Iterative Pratt precedence-climbing parser covering `,`, `//`, update ops, `or`, `and`,
    /// comparisons, `+`/`-`, and `*`/`/`/`%` in a single frame with explicit depth/chain guards.
    fn parse_prec(&mut self, min_prec: u8) -> PResult<Expr> {
        let mut lhs = match self.cur_kind() {
            Tok::Minus | Tok::Try => self.parse_unary()?,
            _ => {
                let e = self.parse_primary()?;
                if is_postfix_start(self.cur_kind()) {
                    self.parse_postfix_chain(e)?
                } else {
                    e
                }
            }
        };
        let max_chain = self.max_depth.saturating_mul(32).max(256);
        let mut chain = 0usize;
        let mut last_nonassoc: Option<u8> = None;

        while let Some((prec, assoc, bkind)) = binop_prec(self.cur_kind()) {
            if prec < min_prec || last_nonassoc == Some(prec) {
                break;
            }
            chain += 1;
            if chain > max_chain {
                return Err(self.err_cur(
                    JqErrorKind::Depth,
                    "expression nesting depth limit exceeded",
                ));
            }
            let off = self.cur_offset();
            self.bump();

            // `a, def f: ...; rest` scopes `def` at comma level without consuming an enclosing `|`.
            if bkind == BinKind::Comma && matches!(self.cur_kind(), Tok::Def) {
                let rhs = self.parse_comma_defs()?;
                return Ok(Expr::new(
                    off,
                    ExprKind::Comma(Box::new(lhs), Box::new(rhs)),
                ));
            }

            let next_min = match assoc {
                Assoc::Left | Assoc::None => prec + 1,
                Assoc::Right => prec,
            };
            self.enter()?;
            let rhs_res = self.parse_prec(next_min);
            self.leave();
            let rhs = rhs_res?;

            let kind = match bkind {
                BinKind::Comma => ExprKind::Comma(Box::new(lhs), Box::new(rhs)),
                BinKind::Alt => ExprKind::Alt(Box::new(lhs), Box::new(rhs)),
                BinKind::Or => ExprKind::Or(Box::new(lhs), Box::new(rhs)),
                BinKind::And => ExprKind::And(Box::new(lhs), Box::new(rhs)),
                BinKind::Update(op) => ExprKind::Update {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                BinKind::Bin(op) => ExprKind::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
            };
            lhs = Expr::new(off, kind);
            last_nonassoc = (assoc == Assoc::None).then_some(prec);
        }
        Ok(lhs)
    }

    #[inline(never)]
    fn parse_comma_defs(&mut self) -> PResult<Expr> {
        self.enter()?;
        let mut defs = Vec::new();
        while matches!(self.cur_kind(), Tok::Def) {
            match self.parse_def_decl() {
                Ok(d) => defs.push(d),
                Err(e) => {
                    self.leave();
                    return Err(e);
                }
            }
        }
        let res = self.parse_prec(PREC_COMMA);
        self.leave();
        let mut r = res?;
        for decl in defs.into_iter().rev() {
            r = Expr::new(
                decl.offset,
                ExprKind::Def {
                    decl: Box::new(decl),
                    rest: Box::new(r),
                },
            );
        }
        Ok(r)
    }

    /// Unary `-` (iterative) and `try <unary> [catch <unary>]`.
    #[inline(never)]
    fn parse_unary(&mut self) -> PResult<Expr> {
        if matches!(self.cur_kind(), Tok::Try) {
            self.enter()?;
            let off = self.cur_offset();
            self.bump();
            let body = match self.parse_unary() {
                Ok(b) => b,
                Err(e) => {
                    self.leave();
                    return Err(e);
                }
            };
            let catch = if matches!(self.cur_kind(), Tok::Catch) {
                self.bump();
                match self.parse_unary() {
                    Ok(c) => Some(Box::new(c)),
                    Err(e) => {
                        self.leave();
                        return Err(e);
                    }
                }
            } else {
                None
            };
            self.leave();
            return Ok(Expr::new(
                off,
                ExprKind::Try {
                    body: Box::new(body),
                    catch,
                },
            ));
        }
        if matches!(self.cur_kind(), Tok::Minus) {
            let mut negs = Vec::new();
            while matches!(self.cur_kind(), Tok::Minus) {
                if self.depth + negs.len() >= self.max_depth {
                    return Err(self.err_cur(
                        JqErrorKind::Depth,
                        "expression nesting depth limit exceeded",
                    ));
                }
                negs.push(self.cur_offset());
                self.bump();
            }
            let mut expr = if matches!(self.cur_kind(), Tok::Try) {
                self.parse_unary()?
            } else {
                let e = self.parse_primary()?;
                if is_postfix_start(self.cur_kind()) {
                    self.parse_postfix_chain(e)?
                } else {
                    e
                }
            };
            for off in negs.into_iter().rev() {
                expr = Expr::new(off, ExprKind::Neg(Box::new(expr)));
            }
            return Ok(expr);
        }
        let e = self.parse_primary()?;
        if is_postfix_start(self.cur_kind()) {
            self.parse_postfix_chain(e)
        } else {
            Ok(e)
        }
    }

    #[inline(never)]
    fn parse_postfix_chain(&mut self, mut expr: Expr) -> PResult<Expr> {
        let max_chain = self.max_depth.saturating_mul(32).max(256);
        let mut chain = 0usize;
        loop {
            chain += 1;
            if chain > max_chain {
                return Err(self.err_cur(
                    JqErrorKind::Depth,
                    "expression nesting depth limit exceeded",
                ));
            }
            let off = self.cur_offset();
            match self.cur_kind() {
                Tok::Field(name) => {
                    let name = name.clone();
                    self.bump();
                    let opt = self.eat_question();
                    expr = Expr::new(
                        off,
                        ExprKind::Field {
                            target: Box::new(expr),
                            name,
                            opt,
                        },
                    );
                }
                Tok::FactField(name) => {
                    let name = name.clone();
                    self.bump();
                    let opt = self.eat_question();
                    expr = Expr::new(
                        off,
                        ExprKind::Fact {
                            target: Box::new(expr),
                            name: FactKey::Static(name),
                            is_attr: false,
                            opt,
                        },
                    );
                }
                Tok::FactDynOpen => {
                    self.bump();
                    let key = self.parse_pipe_level(true)?;
                    self.expect(&Tok::RParen, "expected ')' closing .@(...)")?;
                    let opt = self.eat_question();
                    expr = Expr::new(
                        off,
                        ExprKind::Fact {
                            target: Box::new(expr),
                            name: FactKey::Dynamic(Box::new(key)),
                            is_attr: false,
                            opt,
                        },
                    );
                }
                Tok::AttrField(name) => {
                    let name = name.clone();
                    self.bump();
                    let opt = self.eat_question();
                    expr = Expr::new(
                        off,
                        ExprKind::Fact {
                            target: Box::new(expr),
                            name: FactKey::Static(name),
                            is_attr: true,
                            opt,
                        },
                    );
                }
                Tok::AttrDynOpen => {
                    self.bump();
                    let key = self.parse_pipe_level(true)?;
                    self.expect(&Tok::RBracket, "expected ']' closing .&[...]")?;
                    let opt = self.eat_question();
                    expr = Expr::new(
                        off,
                        ExprKind::Fact {
                            target: Box::new(expr),
                            name: FactKey::Dynamic(Box::new(key)),
                            is_attr: true,
                            opt,
                        },
                    );
                }
                Tok::Dot => {
                    // Postfix `."str"` or `.["..."]` or `.[]` (jq 1.6+ allows `.a.[]` and `.a."b"`).
                    match self.peek_kind(1) {
                        Tok::Str(_) | Tok::StrStart(_) => {
                            self.bump(); // consume '.'
                            let mut key_expr = self.parse_string(JqFormatKind::Text)?;
                            let opt = self.eat_question();
                            expr = match core::mem::replace(&mut key_expr.kind, ExprKind::Null) {
                                ExprKind::Str(s) => Expr::new(
                                    off,
                                    ExprKind::Field {
                                        target: Box::new(expr),
                                        name: s,
                                        opt,
                                    },
                                ),
                                other => {
                                    key_expr.kind = other;
                                    Expr::new(
                                        off,
                                        ExprKind::Index {
                                            target: Box::new(expr),
                                            index: Box::new(key_expr),
                                            opt,
                                        },
                                    )
                                }
                            };
                        }
                        Tok::LBracket => {
                            self.bump(); // consume '.'
                            expr = self.parse_bracket_suffix(expr)?;
                        }
                        _ => break,
                    }
                }
                Tok::LBracket => {
                    expr = self.parse_bracket_suffix(expr)?;
                }
                Tok::Question => {
                    self.bump();
                    expr = Expr::new(off, ExprKind::Optional(Box::new(expr)));
                }
                _ => break,
            }
        }
        Ok(expr)
    }

    fn eat_question(&mut self) -> bool {
        if matches!(self.cur_kind(), Tok::Question) {
            self.bump();
            true
        } else {
            false
        }
    }

    fn parse_bracket_suffix(&mut self, target: Expr) -> PResult<Expr> {
        let off = self.expect(&Tok::LBracket, "expected '['")?;
        if matches!(self.cur_kind(), Tok::RBracket) {
            self.bump();
            return Ok(Expr::new(
                off,
                ExprKind::Iter {
                    target: Box::new(target),
                    opt: self.eat_question(),
                },
            ));
        }
        let start = if matches!(self.cur_kind(), Tok::Colon) {
            None
        } else {
            Some(Box::new(self.parse_pipe_level(true)?))
        };
        let kind = if matches!(self.cur_kind(), Tok::Colon) {
            self.bump();
            let end = if matches!(self.cur_kind(), Tok::RBracket) {
                None
            } else {
                Some(Box::new(self.parse_pipe_level(true)?))
            };
            self.expect(&Tok::RBracket, "expected ']' closing slice")?;
            ExprKind::Slice {
                target: Box::new(target),
                start,
                end,
                opt: self.eat_question(),
            }
        } else {
            self.expect(&Tok::RBracket, "expected ']' closing index")?;
            ExprKind::Index {
                target: Box::new(target),
                index: start.unwrap(),
                opt: self.eat_question(),
            }
        };
        Ok(Expr::new(off, kind))
    }

    fn parse_primary(&mut self) -> PResult<Expr> {
        let off = self.cur_offset();
        match self.cur_kind() {
            Tok::LParen => {
                self.bump();
                let e = self.parse_pipe_level(true)?;
                self.expect(&Tok::RParen, "expected ')'")?;
                Ok(e)
            }
            Tok::LBracket => {
                self.bump();
                let inner = if matches!(self.cur_kind(), Tok::RBracket) {
                    None
                } else {
                    Some(Box::new(self.parse_pipe_level(true)?))
                };
                self.expect(&Tok::RBracket, "expected ']'")?;
                Ok(Expr::new(off, ExprKind::Array(inner)))
            }
            Tok::LBrace => self.parse_object(),
            Tok::If => self.parse_if(),
            Tok::Reduce => self.parse_reduce_or_foreach(false),
            Tok::Foreach => self.parse_reduce_or_foreach(true),
            Tok::Null => {
                self.bump();
                Ok(Expr::new(off, ExprKind::Null))
            }
            Tok::True => {
                self.bump();
                Ok(Expr::new(off, ExprKind::Bool(true)))
            }
            Tok::False => {
                self.bump();
                Ok(Expr::new(off, ExprKind::Bool(false)))
            }
            Tok::Int(v) => {
                let v = *v;
                self.bump();
                Ok(Expr::new(off, ExprKind::Num(NumLit::Int(v))))
            }
            Tok::Float(f) => {
                let f = *f;
                self.bump();
                Ok(Expr::new(off, ExprKind::Num(NumLit::Float(f))))
            }
            Tok::Str(_) | Tok::StrStart(_) => self.parse_string(JqFormatKind::Text),
            _ => self.parse_primary_other(off),
        }
    }

    #[inline(never)]
    fn parse_primary_other(&mut self, off: usize) -> PResult<Expr> {
        match self.cur_kind().clone() {
            // Bare leading `.field`, `.@fact`, `.&attr`, `."str"`, `.[...]` return `Identity`
            // without consuming so `parse_postfix_chain` handles them via a single path.
            Tok::Field(_)
            | Tok::FactField(_)
            | Tok::FactDynOpen
            | Tok::AttrField(_)
            | Tok::AttrDynOpen => Ok(Expr::new(off, ExprKind::Identity)),
            Tok::Dot => {
                if !matches!(
                    self.peek_kind(1),
                    Tok::Str(_) | Tok::StrStart(_) | Tok::LBracket
                ) {
                    self.bump();
                }
                Ok(Expr::new(off, ExprKind::Identity))
            }
            Tok::DotDot => {
                self.bump();
                Ok(Expr::new(off, ExprKind::RecurseDot))
            }
            Tok::BigInt(s) => {
                self.bump();
                Ok(Expr::new(off, ExprKind::Num(NumLit::BigInt(s))))
            }
            Tok::Format(name) => {
                self.bump();
                let fmt = JqFormatKind::from_name(&name).ok_or_else(|| {
                    self.err_at(
                        off,
                        JqErrorKind::Syntax,
                        alloc::format!("@{name} is not a valid format"),
                    )
                })?;
                if matches!(self.cur_kind(), Tok::Str(_) | Tok::StrStart(_)) {
                    self.parse_string(fmt)
                } else {
                    Ok(Expr::new(off, ExprKind::Format(fmt)))
                }
            }
            Tok::Var(name) => {
                self.bump();
                Ok(Expr::new(off, ExprKind::Var(name)))
            }
            Tok::Loc => {
                self.bump();
                Ok(Expr::new(off, ExprKind::Loc))
            }
            Tok::Break => {
                self.bump();
                match self.cur_kind().clone() {
                    Tok::Var(v) => {
                        self.bump();
                        Ok(Expr::new(off, ExprKind::Break(v)))
                    }
                    _ => Err(self.err_cur(JqErrorKind::Syntax, "expected $label after 'break'")),
                }
            }
            Tok::Embed {
                lang,
                body,
                mode,
                raw,
            } => {
                self.bump();
                let arg2 = if matches!(self.cur_kind(), Tok::LParen) {
                    self.bump();
                    let a = self.parse_pipe_level(true)?;
                    self.expect(&Tok::RParen, "expected ')' after embed bindings argument")?;
                    Some(a)
                } else {
                    None
                };
                Ok(Expr::new(
                    off,
                    ExprKind::Embed(Box::new(EmbedExpr {
                        lang,
                        body,
                        mode,
                        raw,
                        arg2,
                    })),
                ))
            }
            Tok::Ident(name) => {
                self.bump();
                let mut args = Vec::new();
                if matches!(self.cur_kind(), Tok::LParen) {
                    self.bump();
                    if !matches!(self.cur_kind(), Tok::RParen) {
                        loop {
                            args.push(self.parse_pipe_level(true)?);
                            if matches!(self.cur_kind(), Tok::Semi) {
                                self.bump();
                            } else {
                                break;
                            }
                        }
                    }
                    self.expect(&Tok::RParen, "expected ')' after call arguments")?;
                }
                Ok(Expr::new(off, ExprKind::Call { name, args }))
            }
            _ => Err(self.err_cur(JqErrorKind::Syntax, "unexpected token in expression")),
        }
    }

    fn parse_string(&mut self, fmt: JqFormatKind) -> PResult<Expr> {
        let off = self.cur_offset();
        match self.cur_kind().clone() {
            Tok::Str(s) => {
                self.bump();
                Ok(Expr::new(off, ExprKind::Str(s)))
            }
            Tok::StrStart(first) => {
                self.bump();
                let mut parts = Vec::new();
                if !first.is_empty() {
                    parts.push(InterpPart::Lit(first));
                }
                loop {
                    let e = self.parse_pipe_level(true)?;
                    parts.push(InterpPart::Expr(e));
                    match self.cur_kind().clone() {
                        Tok::StrMid(mid) => {
                            self.bump();
                            if !mid.is_empty() {
                                parts.push(InterpPart::Lit(mid));
                            }
                        }
                        Tok::StrEnd(tail) => {
                            self.bump();
                            if !tail.is_empty() {
                                parts.push(InterpPart::Lit(tail));
                            }
                            break;
                        }
                        _ => {
                            return Err(self.err_cur(
                                JqErrorKind::Syntax,
                                "unterminated string interpolation",
                            ));
                        }
                    }
                }
                Ok(Expr::new(off, ExprKind::Interp { format: fmt, parts }))
            }
            _ => Err(self.err_cur(JqErrorKind::Syntax, "expected string literal")),
        }
    }

    #[inline(never)]
    fn parse_object(&mut self) -> PResult<Expr> {
        let off = self.expect(&Tok::LBrace, "expected '{'")?;
        let mut entries = Vec::new();
        while !matches!(self.cur_kind(), Tok::RBrace) {
            let key = self.parse_obj_key()?;
            let value = if matches!(self.cur_kind(), Tok::Colon) {
                self.bump();
                Some(self.parse_pipe_level(false)?)
            } else {
                if let ObjKey::Expr(ref ke) = key
                    && !matches!(ke.kind, ExprKind::Str(_) | ExprKind::Interp { .. })
                {
                    return Err(self.err_cur(
                        JqErrorKind::Syntax,
                        "expected ':' after computed object key",
                    ));
                }
                None
            };
            entries.push(ObjEntry { key, value });
            if matches!(self.cur_kind(), Tok::Comma) {
                self.bump();
                if matches!(self.cur_kind(), Tok::RBrace) {
                    return Err(self.err_cur(
                        JqErrorKind::Syntax,
                        "unexpected '}' after trailing comma in object",
                    ));
                }
            } else {
                break;
            }
        }
        self.expect(&Tok::RBrace, "expected '}' closing object")?;
        Ok(Expr::new(off, ExprKind::Object(entries)))
    }

    fn parse_obj_key(&mut self) -> PResult<ObjKey> {
        match self.cur_kind().clone() {
            Tok::Ident(s) => {
                self.bump();
                Ok(ObjKey::Ident(s))
            }
            k if keyword_str(&k).is_some() => {
                let s = String::from(keyword_str(&k).unwrap());
                self.bump();
                Ok(ObjKey::Ident(s))
            }
            Tok::Var(v) => {
                self.bump();
                Ok(ObjKey::Var(v))
            }
            Tok::Loc => {
                self.bump();
                Ok(ObjKey::Loc)
            }
            Tok::Str(_) | Tok::StrStart(_) => {
                let s = self.parse_string(JqFormatKind::Text)?;
                Ok(ObjKey::Expr(s))
            }
            Tok::Format(name) => {
                let off = self.cur_offset();
                self.bump();
                let fmt = JqFormatKind::from_name(&name).ok_or_else(|| {
                    self.err_at(
                        off,
                        JqErrorKind::Syntax,
                        alloc::format!("@{name} is not a valid format"),
                    )
                })?;
                let s = self.parse_string(fmt)?;
                Ok(ObjKey::Expr(s))
            }
            Tok::LParen => {
                let koff = self.cur_offset();
                self.bump();
                let e = self.parse_pipe_level(true)?;
                self.expect(&Tok::RParen, "expected ')' closing computed object key")?;
                if matches!(
                    e.kind,
                    ExprKind::Null
                        | ExprKind::Bool(_)
                        | ExprKind::Num(_)
                        | ExprKind::Array(_)
                        | ExprKind::Object(_)
                ) {
                    return Err(self.err_at(
                        koff,
                        JqErrorKind::Syntax,
                        "Cannot use non-string constant as object key",
                    ));
                }
                Ok(ObjKey::Expr(e))
            }
            _ => Err(self.err_cur(JqErrorKind::Syntax, "expected object key")),
        }
    }

    #[inline(never)]
    fn parse_if(&mut self) -> PResult<Expr> {
        let off = self.expect(&Tok::If, "expected 'if'")?;
        let mut branches = Vec::new();
        loop {
            let c = self.parse_pipe_level(true)?;
            self.expect(&Tok::Then, "expected 'then'")?;
            let t = self.parse_pipe_level(true)?;
            branches.push((c, t));
            if matches!(self.cur_kind(), Tok::Elif) {
                self.bump();
            } else {
                break;
            }
        }
        let else_br = if matches!(self.cur_kind(), Tok::Else) {
            self.bump();
            Some(Box::new(self.parse_pipe_level(true)?))
        } else {
            None
        };
        self.expect(&Tok::End, "expected 'end' closing 'if'")?;
        Ok(Expr::new(off, ExprKind::If { branches, else_br }))
    }

    #[inline(never)]
    fn parse_reduce_or_foreach(&mut self, is_foreach: bool) -> PResult<Expr> {
        let off = self.cur_offset();
        self.bump();
        let source = self.parse_prec(PREC_COMMA)?;
        self.expect(&Tok::As, "expected 'as'")?;
        let mut patterns = vec![self.parse_pattern()?];
        while matches!(self.cur_kind(), Tok::AltPattern) {
            self.bump();
            patterns.push(self.parse_pattern()?);
        }
        self.expect(&Tok::LParen, "expected '('")?;
        let init = self.parse_pipe_level(true)?;
        self.expect(&Tok::Semi, "expected ';'")?;
        let update = self.parse_pipe_level(true)?;
        let extract = if is_foreach && matches!(self.cur_kind(), Tok::Semi) {
            self.bump();
            Some(self.parse_pipe_level(true)?)
        } else {
            None
        };
        self.expect(&Tok::RParen, "expected ')'")?;
        let kind = if is_foreach {
            ExprKind::Foreach(Box::new(ForeachExpr {
                source,
                patterns,
                init,
                update,
                extract,
            }))
        } else {
            ExprKind::Reduce(Box::new((source, patterns, init, update)))
        };
        Ok(Expr::new(off, kind))
    }

    fn parse_pattern(&mut self) -> PResult<Pattern> {
        self.enter()?;
        let res = match self.cur_kind().clone() {
            Tok::Var(v) => {
                self.bump();
                Ok(Pattern::Var(v))
            }
            Tok::LBracket => {
                self.bump();
                let mut pats = Vec::new();
                while !matches!(self.cur_kind(), Tok::RBracket) {
                    pats.push(self.parse_pattern()?);
                    if matches!(self.cur_kind(), Tok::Comma) {
                        self.bump();
                    } else {
                        break;
                    }
                }
                self.expect(&Tok::RBracket, "expected ']' closing array pattern")?;
                if pats.is_empty() {
                    return Err(
                        self.err_cur(JqErrorKind::Syntax, "empty array pattern is not allowed")
                    );
                }
                Ok(Pattern::Array(pats))
            }
            Tok::LBrace => {
                self.bump();
                let mut entries = Vec::new();
                while !matches!(self.cur_kind(), Tok::RBrace) {
                    let entry = match self.cur_kind().clone() {
                        Tok::Var(v) => {
                            self.bump();
                            if matches!(self.cur_kind(), Tok::Colon) {
                                self.bump();
                                let pat = self.parse_pattern()?;
                                ObjPatEntry {
                                    key: ObjPatKey::Static(v.clone()),
                                    var_binding: Some(v),
                                    pat,
                                }
                            } else {
                                ObjPatEntry {
                                    key: ObjPatKey::Static(v.clone()),
                                    var_binding: None,
                                    pat: Pattern::Var(v),
                                }
                            }
                        }
                        Tok::Ident(k) | Tok::Str(k) => {
                            self.bump();
                            self.expect(&Tok::Colon, "expected ':' in object pattern")?;
                            ObjPatEntry {
                                key: ObjPatKey::Static(k),
                                var_binding: None,
                                pat: self.parse_pattern()?,
                            }
                        }
                        k if keyword_str(&k).is_some() => {
                            let s = String::from(keyword_str(&k).unwrap());
                            self.bump();
                            self.expect(&Tok::Colon, "expected ':' in object pattern")?;
                            ObjPatEntry {
                                key: ObjPatKey::Static(s),
                                var_binding: None,
                                pat: self.parse_pattern()?,
                            }
                        }
                        Tok::LParen => {
                            let koff = self.cur_offset();
                            self.bump();
                            let ke = self.parse_pipe_level(true)?;
                            self.expect(&Tok::RParen, "expected ')' in dynamic pattern key")?;
                            if matches!(
                                ke.kind,
                                ExprKind::Null
                                    | ExprKind::Bool(_)
                                    | ExprKind::Num(_)
                                    | ExprKind::Array(_)
                                    | ExprKind::Object(_)
                            ) {
                                return Err(self.err_at(
                                    koff,
                                    JqErrorKind::Syntax,
                                    "Cannot use non-string constant as pattern key",
                                ));
                            }
                            self.expect(&Tok::Colon, "expected ':' in object pattern")?;
                            ObjPatEntry {
                                key: ObjPatKey::Dynamic(Box::new(ke)),
                                var_binding: None,
                                pat: self.parse_pattern()?,
                            }
                        }
                        _ => {
                            return Err(self.err_cur(
                                JqErrorKind::Syntax,
                                "expected key or $var in object pattern",
                            ));
                        }
                    };
                    entries.push(entry);
                    if matches!(self.cur_kind(), Tok::Comma) {
                        self.bump();
                    } else {
                        break;
                    }
                }
                self.expect(&Tok::RBrace, "expected '}' closing object pattern")?;
                if entries.is_empty() {
                    return Err(
                        self.err_cur(JqErrorKind::Syntax, "empty object pattern is not allowed")
                    );
                }
                Ok(Pattern::Object(entries))
            }
            _ => Err(self.err_cur(JqErrorKind::Syntax, "expected binding pattern")),
        };
        self.leave();
        res
    }
}

fn keyword_str(t: &Tok) -> Option<&'static str> {
    Some(match t {
        Tok::As => "as",
        Tok::Def => "def",
        Tok::If => "if",
        Tok::Then => "then",
        Tok::Elif => "elif",
        Tok::Else => "else",
        Tok::End => "end",
        Tok::And => "and",
        Tok::Or => "or",
        Tok::Reduce => "reduce",
        Tok::Foreach => "foreach",
        Tok::Try => "try",
        Tok::Catch => "catch",
        Tok::Label => "label",
        Tok::Break => "break",
        Tok::Import => "import",
        Tok::Include => "include",
        Tok::Module => "module",
        Tok::True => "true",
        Tok::False => "false",
        Tok::Null => "null",
        _ => return None,
    })
}

/// Converts a constant jq AST literal (for `module {...};` or `import ... {...};`) into JSON text.
pub(crate) fn const_expr_to_json(
    e: &Expr,
    src: &str,
    file: &str,
    off: usize,
) -> Result<String, JqError> {
    let mut out = String::new();
    write_const_json(e, &mut out, src, file, off)?;
    Ok(out)
}

fn write_const_json(
    e: &Expr,
    out: &mut String,
    src: &str,
    file: &str,
    off: usize,
) -> Result<(), JqError> {
    use core::fmt::Write as _;
    match &e.kind {
        ExprKind::Null => out.push_str("null"),
        ExprKind::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        ExprKind::Num(NumLit::Int(n)) => {
            let _ = write!(out, "{n}");
        }
        ExprKind::Num(NumLit::BigInt(s)) => out.push_str(s),
        ExprKind::Num(NumLit::Float(f)) => {
            if f.is_finite() {
                let _ = write!(out, "{f}");
            } else {
                out.push_str("null");
            }
        }
        ExprKind::Neg(inner) => match &inner.kind {
            ExprKind::Num(NumLit::Int(n)) => {
                let _ = write!(out, "{}", -i128::from(*n));
            }
            ExprKind::Num(NumLit::Float(f)) => {
                let _ = write!(out, "{}", -*f);
            }
            _ => {
                return Err(JqError::at(
                    src,
                    file,
                    off,
                    JqErrorKind::Syntax,
                    "Module metadata must be constant",
                ));
            }
        },
        ExprKind::Str(s) => write_json_escaped(s, out),
        ExprKind::Array(inner) => {
            out.push('[');
            if let Some(body) = inner {
                let mut items = Vec::new();
                flatten_comma(body, &mut items);
                for (idx, it) in items.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    write_const_json(it, out, src, file, off)?;
                }
            }
            out.push(']');
        }
        ExprKind::Object(entries) => {
            out.push('{');
            for (idx, ent) in entries.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                let k = match &ent.key {
                    ObjKey::Ident(s) => s.as_str(),
                    ObjKey::Expr(Expr {
                        kind: ExprKind::Str(s),
                        ..
                    }) => s.as_str(),
                    _ => {
                        return Err(JqError::at(
                            src,
                            file,
                            off,
                            JqErrorKind::Syntax,
                            "Module metadata keys must be constant strings",
                        ));
                    }
                };
                write_json_escaped(k, out);
                out.push(':');
                let Some(val) = &ent.value else {
                    return Err(JqError::at(
                        src,
                        file,
                        off,
                        JqErrorKind::Syntax,
                        "Module metadata must be constant",
                    ));
                };
                write_const_json(val, out, src, file, off)?;
            }
            out.push('}');
        }
        _ => {
            return Err(JqError::at(
                src,
                file,
                off,
                JqErrorKind::Syntax,
                "Module metadata must be constant",
            ));
        }
    }
    Ok(())
}

#[inline]
fn is_postfix_start(t: &Tok) -> bool {
    matches!(
        t,
        Tok::Field(_)
            | Tok::FactField(_)
            | Tok::FactDynOpen
            | Tok::AttrField(_)
            | Tok::AttrDynOpen
            | Tok::Dot
            | Tok::LBracket
            | Tok::Question
    )
}

const PREC_COMMA: u8 = 1;
const PREC_ALT: u8 = 2;
const PREC_UPDATE: u8 = 3;
const PREC_OR: u8 = 4;
const PREC_AND: u8 = 5;
const PREC_CMP: u8 = 6;
const PREC_ADD: u8 = 7;
const PREC_MUL: u8 = 8;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Assoc {
    Left,
    Right,
    None,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BinKind {
    Comma,
    Alt,
    Or,
    And,
    Update(UpdateOp),
    Bin(JqBinOp),
}

fn binop_prec(tok: &Tok) -> Option<(u8, Assoc, BinKind)> {
    Some(match tok {
        Tok::Comma => (PREC_COMMA, Assoc::Left, BinKind::Comma),
        Tok::Alt => (PREC_ALT, Assoc::Right, BinKind::Alt),
        Tok::Assign => (PREC_UPDATE, Assoc::Right, BinKind::Update(UpdateOp::Assign)),
        Tok::UpdatePipe => (PREC_UPDATE, Assoc::Right, BinKind::Update(UpdateOp::Modify)),
        Tok::UpdateAdd => (PREC_UPDATE, Assoc::Right, BinKind::Update(UpdateOp::Add)),
        Tok::UpdateSub => (PREC_UPDATE, Assoc::Right, BinKind::Update(UpdateOp::Sub)),
        Tok::UpdateMul => (PREC_UPDATE, Assoc::Right, BinKind::Update(UpdateOp::Mul)),
        Tok::UpdateDiv => (PREC_UPDATE, Assoc::Right, BinKind::Update(UpdateOp::Div)),
        Tok::UpdateMod => (PREC_UPDATE, Assoc::Right, BinKind::Update(UpdateOp::Mod)),
        Tok::UpdateAlt => (PREC_UPDATE, Assoc::Right, BinKind::Update(UpdateOp::Alt)),
        Tok::Or => (PREC_OR, Assoc::Left, BinKind::Or),
        Tok::And => (PREC_AND, Assoc::Left, BinKind::And),
        Tok::Eq => (PREC_CMP, Assoc::None, BinKind::Bin(JqBinOp::Eq)),
        Tok::Ne => (PREC_CMP, Assoc::None, BinKind::Bin(JqBinOp::Ne)),
        Tok::Lt => (PREC_CMP, Assoc::None, BinKind::Bin(JqBinOp::Lt)),
        Tok::Le => (PREC_CMP, Assoc::None, BinKind::Bin(JqBinOp::Le)),
        Tok::Gt => (PREC_CMP, Assoc::None, BinKind::Bin(JqBinOp::Gt)),
        Tok::Ge => (PREC_CMP, Assoc::None, BinKind::Bin(JqBinOp::Ge)),
        Tok::Plus => (PREC_ADD, Assoc::Left, BinKind::Bin(JqBinOp::Add)),
        Tok::Minus => (PREC_ADD, Assoc::Left, BinKind::Bin(JqBinOp::Sub)),
        Tok::Star => (PREC_MUL, Assoc::Left, BinKind::Bin(JqBinOp::Mul)),
        Tok::Slash => (PREC_MUL, Assoc::Left, BinKind::Bin(JqBinOp::Div)),
        Tok::Percent => (PREC_MUL, Assoc::Left, BinKind::Bin(JqBinOp::Mod)),
        _ => return None,
    })
}

fn flatten_comma<'a>(root: &'a Expr, out: &mut Vec<&'a Expr>) {
    let mut stack = vec![root];
    while let Some(e) = stack.pop() {
        match &e.kind {
            ExprKind::Comma(a, b) => {
                stack.push(b);
                stack.push(a);
            }
            _ => out.push(e),
        }
    }
}

pub(crate) fn write_json_escaped(s: &str, out: &mut String) {
    use core::fmt::Write as _;
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}
