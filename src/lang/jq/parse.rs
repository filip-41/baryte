//! Full jq 1.8.2 Pratt + recursive-descent parser with explicit recursion depth cap.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::{vec, vec::Vec};

use crate::ir::{JqBinOp, JqFormatKind};

use super::ast::{ExprKind as EK, *};
use super::lex::{Tok as T, Token, lex};
use super::{JqError, JqErrorKind};

type PResult<R> = Result<R, Box<JqError>>;

#[inline]
fn ex(off: usize, kind: EK) -> Expr {
    Expr::new(off, kind)
}
#[inline]
fn bx(e: Expr) -> Box<Expr> {
    Box::new(e)
}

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
    let mut p = Parser::new(src, file, max_depth)?;
    let module_meta_json = if p.eat(&T::Module) {
        let m_off = p.cur_offset();
        let meta = p.parse_object().map_err(|e| *e)?;
        let json = const_expr_to_json(&meta, src, file, m_off)?;
        p.expect(&T::Semi, "expected ';' after module header")
            .map_err(|e| *e)?;
        Some(json)
    } else {
        None
    };
    let mut imports = Vec::new();
    while matches!(p.cur_kind(), T::Import | T::Include) {
        imports.push(p.parse_import().map_err(|e| *e)?);
    }
    let (body, is_library_only) = p.parse_top_defs_or_expr().map_err(|e| *e)?;
    if !matches!(p.cur_kind(), T::Eof) {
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
    Parser::new(src, "<builtin>", max_depth)?
        .parse_def_decl()
        .map_err(|e| *e)
}

fn wrap_defs(defs: Vec<DefDecl>, mut body: Expr) -> Expr {
    for decl in defs.into_iter().rev() {
        body = ex(
            decl.offset,
            EK::Def {
                decl: Box::new(decl),
                rest: bx(body),
            },
        );
    }
    body
}

#[inline]
fn is_non_str_const(k: &EK) -> bool {
    matches!(
        k,
        EK::Null | EK::Bool(_) | EK::Num(_) | EK::Array(_) | EK::Object(_)
    )
}

impl<'a> Parser<'a> {
    fn new(src: &'a str, file: &'a str, max_depth: usize) -> Result<Self, JqError> {
        Ok(Self {
            src,
            file,
            toks: lex(src, file, max_depth)?,
            pos: 0,
            depth: 0,
            max_depth,
        })
    }

    #[inline]
    fn cur(&self) -> &Token {
        &self.toks[self.pos.min(self.toks.len() - 1)]
    }
    #[inline]
    fn cur_kind(&self) -> &T {
        &self.cur().kind
    }
    #[inline]
    fn cur_offset(&self) -> usize {
        self.cur().offset
    }
    #[inline]
    fn peek_kind(&self, ahead: usize) -> &T {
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
    fn eat(&mut self, want: &T) -> bool {
        if self.cur_kind() == want {
            self.bump();
            true
        } else {
            false
        }
    }

    #[inline]
    fn with_depth<R>(&mut self, f: impl FnOnce(&mut Self) -> PResult<R>) -> PResult<R> {
        self.depth += 1;
        if self.depth > self.max_depth {
            self.depth -= 1;
            return Err(self.err_cur(
                JqErrorKind::Depth,
                "expression nesting depth limit exceeded",
            ));
        }
        let r = f(self);
        self.depth -= 1;
        r
    }

    fn err_cur(&self, kind: JqErrorKind, msg: impl Into<String>) -> Box<JqError> {
        self.err_at(self.cur_offset(), kind, msg)
    }
    fn err_at(&self, off: usize, kind: JqErrorKind, msg: impl Into<String>) -> Box<JqError> {
        Box::new(JqError::at(self.src, self.file, off, kind, msg))
    }

    fn expect(&mut self, want: &T, msg: &str) -> PResult<usize> {
        if self.cur_kind() == want {
            let off = self.cur_offset();
            self.bump();
            Ok(off)
        } else {
            Err(self.err_cur(JqErrorKind::Syntax, msg))
        }
    }

    fn parse_sep<R>(
        &mut self,
        sep: &T,
        end: &T,
        mut f: impl FnMut(&mut Self) -> PResult<R>,
    ) -> PResult<Vec<R>> {
        let mut out = Vec::new();
        while self.cur_kind() != end {
            out.push(f(self)?);
            if !self.eat(sep) {
                break;
            }
        }
        Ok(out)
    }

    fn parse_defs(&mut self) -> PResult<Vec<DefDecl>> {
        let mut defs = Vec::new();
        while matches!(self.cur_kind(), T::Def) {
            defs.push(self.parse_def_decl()?);
        }
        Ok(defs)
    }

    fn parse_alt_patterns(&mut self) -> PResult<Vec<Pattern>> {
        let mut pats = vec![self.parse_pattern()?];
        while self.eat(&T::AltPattern) {
            pats.push(self.parse_pattern()?);
        }
        Ok(pats)
    }

    fn eat_static_key(&mut self) -> Option<String> {
        let s = match self.cur_kind() {
            T::Ident(s) | T::Str(s) => s.clone(),
            k => String::from(keyword_str(k)?),
        };
        self.bump();
        Some(s)
    }

    fn parse_import(&mut self) -> PResult<ImportDecl> {
        let (off, is_import) = (self.cur_offset(), matches!(self.cur_kind(), T::Import));
        self.bump();
        let T::Str(path) = self.cur_kind().clone() else {
            return Err(self.err_cur(JqErrorKind::Syntax, "expected module path string"));
        };
        self.bump();
        let (alias, is_data) = if is_import {
            self.expect(&T::As, "expected 'as' in import statement")?;
            let pair = match self.cur_kind().clone() {
                T::Ident(a) => (Some(a), false),
                T::Var(v) => (Some(v), true),
                _ => {
                    return Err(self.err_cur(
                        JqErrorKind::Syntax,
                        "expected module alias identifier or $variable after 'as'",
                    ));
                }
            };
            self.bump();
            pair
        } else {
            (None, false)
        };
        let meta = matches!(self.cur_kind(), T::LBrace)
            .then(|| -> PResult<Expr> {
                let mo = self.cur_offset();
                let e = self.parse_object()?;
                let _ = const_expr_to_json(&e, self.src, self.file, mo).map_err(Box::new)?;
                Ok(e)
            })
            .transpose()?;
        self.expect(&T::Semi, "expected ';' after import/include statement")?;
        Ok(ImportDecl {
            path,
            alias,
            is_data,
            meta,
            offset: off,
        })
    }

    fn parse_top_defs_or_expr(&mut self) -> PResult<(Expr, bool)> {
        if matches!(self.cur_kind(), T::Eof) {
            return Ok((ex(self.cur_offset(), EK::Identity), true));
        }
        let defs = self.parse_defs()?;
        let is_lib = matches!(self.cur_kind(), T::Eof);
        let body = if is_lib {
            ex(self.cur_offset(), EK::Identity)
        } else {
            self.parse_pipe_level(true)?
        };
        Ok((wrap_defs(defs, body), is_lib))
    }

    fn parse_pipe_level(&mut self, allow_comma: bool) -> PResult<Expr> {
        self.with_depth(|p| {
            if matches!(p.cur_kind(), T::Def | T::Label) {
                return p.parse_pipe_def_or_label(allow_comma);
            }
            let lhs = p.parse_prec(if allow_comma { PREC_COMMA } else { PREC_ALT })?;
            let off = p.cur_offset();
            if p.eat(&T::As) {
                let pats = p.parse_alt_patterns()?;
                p.expect(&T::Pipe, "expected '|' after 'as' pattern")?;
                Ok(ex(
                    off,
                    EK::Bind(Box::new((lhs, pats, p.parse_pipe_level(allow_comma)?))),
                ))
            } else if p.eat(&T::Pipe) {
                Ok(ex(
                    off,
                    EK::Pipe(bx(lhs), bx(p.parse_pipe_level(allow_comma)?)),
                ))
            } else {
                Ok(lhs)
            }
        })
    }

    #[inline(never)]
    fn parse_pipe_def_or_label(&mut self, allow_comma: bool) -> PResult<Expr> {
        let defs = self.parse_defs()?;
        let expr = if matches!(self.cur_kind(), T::Label) {
            let off = self.cur_offset();
            self.bump();
            let T::Var(name) = self.cur_kind().clone() else {
                return Err(self.err_cur(JqErrorKind::Syntax, "expected $label after 'label'"));
            };
            self.bump();
            self.expect(&T::Pipe, "expected '|' after label $name")?;
            ex(
                off,
                EK::Label {
                    name,
                    body: bx(self.parse_pipe_level(allow_comma)?),
                },
            )
        } else {
            self.parse_pipe_level(allow_comma)?
        };
        Ok(wrap_defs(defs, expr))
    }

    fn parse_def_decl(&mut self) -> PResult<DefDecl> {
        let off = self.expect(&T::Def, "expected 'def'")?;
        let T::Ident(name) = self.cur_kind().clone() else {
            return Err(self.err_cur(JqErrorKind::Syntax, "expected function name after 'def'"));
        };
        self.bump();
        if name.contains("::") {
            return Err(self.err_at(
                off,
                JqErrorKind::Syntax,
                "function definition name cannot contain '::'",
            ));
        }
        let params = if self.eat(&T::LParen) {
            let ps = self.parse_sep(&T::Semi, &T::RParen, |p| {
                let (pname, is_value) = match p.cur_kind().clone() {
                    T::Ident(n) => (n, false),
                    T::Var(v) => (v, true),
                    _ => {
                        return Err(
                            p.err_cur(JqErrorKind::Syntax, "expected parameter name in def(...)")
                        );
                    }
                };
                p.bump();
                Ok(DefParam {
                    name: pname,
                    is_value,
                })
            })?;
            self.expect(&T::RParen, "expected ')' after def parameters")?;
            ps
        } else {
            Vec::new()
        };
        self.expect(&T::Colon, "expected ':' after def signature")?;
        let body = self.parse_pipe_level(true)?;
        self.expect(&T::Semi, "expected ';' after def body")?;
        Ok(DefDecl {
            name,
            params,
            body: bx(body),
            offset: off,
        })
    }

    fn parse_prec(&mut self, min_prec: u8) -> PResult<Expr> {
        let mut lhs = self.parse_atom_or_unary()?;
        let max_chain = self.max_depth.saturating_mul(32).max(256);
        let (mut chain, mut last_nonassoc) = (0usize, None::<u8>);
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
            if bkind == BinKind::Comma && matches!(self.cur_kind(), T::Def) {
                let rhs = self.with_depth(|p| {
                    let ds = p.parse_defs()?;
                    Ok(wrap_defs(ds, p.parse_prec(PREC_COMMA)?))
                })?;
                return Ok(ex(off, EK::Comma(bx(lhs), bx(rhs))));
            }
            let rhs = self.with_depth(|p| {
                p.parse_prec(if assoc == Assoc::Right {
                    prec
                } else {
                    prec + 1
                })
            })?;
            lhs = ex(
                off,
                match bkind {
                    BinKind::Comma => EK::Comma(bx(lhs), bx(rhs)),
                    BinKind::Alt => EK::Alt(bx(lhs), bx(rhs)),
                    BinKind::Or => EK::Or(bx(lhs), bx(rhs)),
                    BinKind::And => EK::And(bx(lhs), bx(rhs)),
                    BinKind::Update(op) => EK::Update {
                        op,
                        lhs: bx(lhs),
                        rhs: bx(rhs),
                    },
                    BinKind::Bin(op) => EK::Binary {
                        op,
                        lhs: bx(lhs),
                        rhs: bx(rhs),
                    },
                },
            );
            last_nonassoc = (assoc == Assoc::None).then_some(prec);
        }
        Ok(lhs)
    }

    fn parse_atom_or_unary(&mut self) -> PResult<Expr> {
        match self.cur_kind() {
            T::Minus | T::Try => self.parse_unary(),
            _ => {
                let e = self.parse_primary()?;
                if is_postfix_start(self.cur_kind()) {
                    self.parse_postfix_chain(e)
                } else {
                    Ok(e)
                }
            }
        }
    }

    #[inline(never)]
    fn parse_unary(&mut self) -> PResult<Expr> {
        if matches!(self.cur_kind(), T::Try) {
            return self.with_depth(|p| {
                let off = p.cur_offset();
                p.bump();
                let body = p.parse_unary()?;
                let catch = p
                    .eat(&T::Catch)
                    .then(|| p.parse_unary().map(bx))
                    .transpose()?;
                Ok(ex(
                    off,
                    EK::Try {
                        body: bx(body),
                        catch,
                    },
                ))
            });
        }
        if matches!(self.cur_kind(), T::Minus) {
            let mut negs = Vec::new();
            while matches!(self.cur_kind(), T::Minus) {
                if self.depth + negs.len() >= self.max_depth {
                    return Err(self.err_cur(
                        JqErrorKind::Depth,
                        "expression nesting depth limit exceeded",
                    ));
                }
                negs.push(self.cur_offset());
                self.bump();
            }
            let mut expr = if matches!(self.cur_kind(), T::Try) {
                self.parse_unary()?
            } else {
                self.parse_atom_or_unary()?
            };
            for off in negs.into_iter().rev() {
                expr = ex(off, EK::Neg(bx(expr)));
            }
            return Ok(expr);
        }
        self.parse_atom_or_unary()
    }

    #[inline(never)]
    fn parse_postfix_chain(&mut self, mut expr: Expr) -> PResult<Expr> {
        let max_chain = self.max_depth.saturating_mul(32).max(256);
        for _ in 0..max_chain {
            let off = self.cur_offset();
            match self.cur_kind().clone() {
                T::Field(name) => {
                    self.bump();
                    expr = ex(
                        off,
                        EK::Field {
                            target: bx(expr),
                            name,
                            opt: self.eat(&T::Question),
                        },
                    );
                }
                T::FactField(name) | T::AttrField(name) => {
                    let is_attr = matches!(self.cur_kind(), T::AttrField(_));
                    self.bump();
                    expr = ex(
                        off,
                        EK::Fact {
                            target: bx(expr),
                            name: FactKey::Static(name),
                            is_attr,
                            opt: self.eat(&T::Question),
                        },
                    );
                }
                T::FactDynOpen | T::AttrDynOpen => {
                    let is_attr = matches!(self.cur_kind(), T::AttrDynOpen);
                    self.bump();
                    let key = self.parse_pipe_level(true)?;
                    self.expect(
                        if is_attr { &T::RBracket } else { &T::RParen },
                        if is_attr {
                            "expected ']' closing .&[...]"
                        } else {
                            "expected ')' closing .@(...)"
                        },
                    )?;
                    expr = ex(
                        off,
                        EK::Fact {
                            target: bx(expr),
                            name: FactKey::Dynamic(bx(key)),
                            is_attr,
                            opt: self.eat(&T::Question),
                        },
                    );
                }
                T::Dot => match self.peek_kind(1) {
                    T::Str(_) | T::StrStart(_) => {
                        self.bump();
                        let mut ke = self.parse_string(JqFormatKind::Text)?;
                        let opt = self.eat(&T::Question);
                        expr = match core::mem::replace(&mut ke.kind, EK::Null) {
                            EK::Str(name) => ex(
                                off,
                                EK::Field {
                                    target: bx(expr),
                                    name,
                                    opt,
                                },
                            ),
                            other => {
                                ke.kind = other;
                                ex(
                                    off,
                                    EK::Index {
                                        target: bx(expr),
                                        index: bx(ke),
                                        opt,
                                    },
                                )
                            }
                        };
                    }
                    T::LBracket => {
                        self.bump();
                        expr = self.parse_bracket_suffix(expr)?;
                    }
                    _ => return Ok(expr),
                },
                T::LBracket => expr = self.parse_bracket_suffix(expr)?,
                T::Question => {
                    self.bump();
                    expr = ex(off, EK::Optional(bx(expr)));
                }
                _ => return Ok(expr),
            }
        }
        Err(self.err_cur(
            JqErrorKind::Depth,
            "expression nesting depth limit exceeded",
        ))
    }

    fn parse_bracket_suffix(&mut self, target: Expr) -> PResult<Expr> {
        let off = self.expect(&T::LBracket, "expected '['")?;
        if self.eat(&T::RBracket) {
            return Ok(ex(
                off,
                EK::Iter {
                    target: bx(target),
                    opt: self.eat(&T::Question),
                },
            ));
        }
        let start = (!matches!(self.cur_kind(), T::Colon))
            .then(|| self.parse_pipe_level(true).map(bx))
            .transpose()?;
        let kind = if self.eat(&T::Colon) {
            let end = (!matches!(self.cur_kind(), T::RBracket))
                .then(|| self.parse_pipe_level(true).map(bx))
                .transpose()?;
            self.expect(&T::RBracket, "expected ']' closing slice")?;
            EK::Slice {
                target: bx(target),
                start,
                end,
                opt: self.eat(&T::Question),
            }
        } else {
            self.expect(&T::RBracket, "expected ']' closing index")?;
            EK::Index {
                target: bx(target),
                index: start.unwrap(),
                opt: self.eat(&T::Question),
            }
        };
        Ok(ex(off, kind))
    }

    fn parse_primary(&mut self) -> PResult<Expr> {
        let off = self.cur_offset();
        macro_rules! tok {
            ($k:expr) => {{
                self.bump();
                Ok(ex(off, $k))
            }};
        }
        match *self.cur_kind() {
            T::LParen => {
                self.bump();
                let e = self.parse_pipe_level(true)?;
                self.expect(&T::RParen, "expected ')'")?;
                Ok(e)
            }
            T::LBracket => {
                self.bump();
                let inner = (!matches!(self.cur_kind(), T::RBracket))
                    .then(|| self.parse_pipe_level(true).map(bx))
                    .transpose()?;
                self.expect(&T::RBracket, "expected ']'")?;
                Ok(ex(off, EK::Array(inner)))
            }
            T::LBrace => self.parse_object(),
            T::If => self.parse_if(),
            T::Reduce => self.parse_reduce_or_foreach(false),
            T::Foreach => self.parse_reduce_or_foreach(true),
            T::Null => tok!(EK::Null),
            T::True => tok!(EK::Bool(true)),
            T::False => tok!(EK::Bool(false)),
            T::Int(v) => tok!(EK::Num(NumLit::Int(v))),
            T::Float(f) => tok!(EK::Num(NumLit::Float(f))),
            T::Str(_) | T::StrStart(_) => self.parse_string(JqFormatKind::Text),
            _ => self.parse_primary_other(off),
        }
    }

    #[inline(never)]
    fn parse_primary_other(&mut self, off: usize) -> PResult<Expr> {
        macro_rules! tok {
            ($k:expr) => {{
                self.bump();
                Ok(ex(off, $k))
            }};
        }
        match self.cur_kind().clone() {
            T::Field(_) | T::FactField(_) | T::FactDynOpen | T::AttrField(_) | T::AttrDynOpen => {
                Ok(ex(off, EK::Identity))
            }
            T::Dot => {
                if !matches!(self.peek_kind(1), T::Str(_) | T::StrStart(_) | T::LBracket) {
                    self.bump();
                }
                Ok(ex(off, EK::Identity))
            }
            T::DotDot => tok!(EK::RecurseDot),
            T::BigInt(s) => tok!(EK::Num(NumLit::BigInt(s))),
            T::Var(name) => tok!(EK::Var(name)),
            T::Loc => tok!(EK::Loc),
            T::Format(name) => {
                self.bump();
                let fmt = JqFormatKind::from_name(&name).ok_or_else(|| {
                    self.err_at(
                        off,
                        JqErrorKind::Syntax,
                        alloc::format!("@{name} is not a valid format"),
                    )
                })?;
                if matches!(self.cur_kind(), T::Str(_) | T::StrStart(_)) {
                    self.parse_string(fmt)
                } else {
                    Ok(ex(off, EK::Format(fmt)))
                }
            }
            T::Break => {
                self.bump();
                let T::Var(v) = self.cur_kind().clone() else {
                    return Err(self.err_cur(JqErrorKind::Syntax, "expected $label after 'break'"));
                };
                tok!(EK::Break(v))
            }
            T::Embed {
                lang,
                body,
                mode,
                raw,
            } => {
                self.bump();
                let arg2 = self
                    .eat(&T::LParen)
                    .then(|| -> PResult<Expr> {
                        let a = self.parse_pipe_level(true)?;
                        self.expect(&T::RParen, "expected ')' after embed bindings argument")?;
                        Ok(a)
                    })
                    .transpose()?;
                Ok(ex(
                    off,
                    EK::Embed(Box::new(EmbedExpr {
                        lang,
                        body,
                        mode,
                        raw,
                        arg2,
                    })),
                ))
            }
            T::Ident(name) => {
                self.bump();
                let args = if self.eat(&T::LParen) {
                    let xs = self.parse_sep(&T::Semi, &T::RParen, |p| p.parse_pipe_level(true))?;
                    self.expect(&T::RParen, "expected ')' after call arguments")?;
                    xs
                } else {
                    Vec::new()
                };
                Ok(ex(off, EK::Call { name, args }))
            }
            _ => Err(self.err_cur(JqErrorKind::Syntax, "unexpected token in expression")),
        }
    }

    fn parse_string(&mut self, fmt: JqFormatKind) -> PResult<Expr> {
        let off = self.cur_offset();
        match self.cur_kind().clone() {
            T::Str(s) => {
                self.bump();
                Ok(ex(off, EK::Str(s)))
            }
            T::StrStart(first) => {
                self.bump();
                let mut parts = Vec::new();
                if !first.is_empty() {
                    parts.push(InterpPart::Lit(first));
                }
                loop {
                    parts.push(InterpPart::Expr(self.parse_pipe_level(true)?));
                    match self.cur_kind().clone() {
                        T::StrMid(m) => {
                            self.bump();
                            if !m.is_empty() {
                                parts.push(InterpPart::Lit(m));
                            }
                        }
                        T::StrEnd(t) => {
                            self.bump();
                            if !t.is_empty() {
                                parts.push(InterpPart::Lit(t));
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
                Ok(ex(off, EK::Interp { format: fmt, parts }))
            }
            _ => Err(self.err_cur(JqErrorKind::Syntax, "expected string literal")),
        }
    }

    #[inline(never)]
    fn parse_object(&mut self) -> PResult<Expr> {
        let off = self.expect(&T::LBrace, "expected '{'")?;
        let mut entries = Vec::new();
        while !matches!(self.cur_kind(), T::RBrace) {
            let key = self.parse_obj_key()?;
            let value = if self.eat(&T::Colon) {
                Some(self.parse_pipe_level(false)?)
            } else {
                if let ObjKey::Expr(ref ke) = key
                    && !matches!(ke.kind, EK::Str(_) | EK::Interp { .. })
                {
                    return Err(self.err_cur(
                        JqErrorKind::Syntax,
                        "expected ':' after computed object key",
                    ));
                }
                None
            };
            entries.push(ObjEntry { key, value });
            if self.eat(&T::Comma) {
                if matches!(self.cur_kind(), T::RBrace) {
                    return Err(self.err_cur(
                        JqErrorKind::Syntax,
                        "unexpected '}' after trailing comma in object",
                    ));
                }
            } else {
                break;
            }
        }
        self.expect(&T::RBrace, "expected '}' closing object")?;
        Ok(ex(off, EK::Object(entries)))
    }

    fn parse_obj_key(&mut self) -> PResult<ObjKey> {
        match self.cur_kind().clone() {
            T::Str(_) | T::StrStart(_) => Ok(ObjKey::Expr(self.parse_string(JqFormatKind::Text)?)),
            T::Var(v) => {
                self.bump();
                Ok(ObjKey::Var(v))
            }
            T::Loc => {
                self.bump();
                Ok(ObjKey::Loc)
            }
            T::Format(name) => {
                let off = self.cur_offset();
                self.bump();
                let fmt = JqFormatKind::from_name(&name).ok_or_else(|| {
                    self.err_at(
                        off,
                        JqErrorKind::Syntax,
                        alloc::format!("@{name} is not a valid format"),
                    )
                })?;
                Ok(ObjKey::Expr(self.parse_string(fmt)?))
            }
            T::LParen => {
                let koff = self.cur_offset();
                self.bump();
                let e = self.parse_pipe_level(true)?;
                self.expect(&T::RParen, "expected ')' closing computed object key")?;
                if is_non_str_const(&e.kind) {
                    return Err(self.err_at(
                        koff,
                        JqErrorKind::Syntax,
                        "Cannot use non-string constant as object key",
                    ));
                }
                Ok(ObjKey::Expr(e))
            }
            _ => self
                .eat_static_key()
                .map(ObjKey::Ident)
                .ok_or_else(|| self.err_cur(JqErrorKind::Syntax, "expected object key")),
        }
    }

    #[inline(never)]
    fn parse_if(&mut self) -> PResult<Expr> {
        let off = self.expect(&T::If, "expected 'if'")?;
        let mut branches = Vec::new();
        loop {
            let c = self.parse_pipe_level(true)?;
            self.expect(&T::Then, "expected 'then'")?;
            branches.push((c, self.parse_pipe_level(true)?));
            if !self.eat(&T::Elif) {
                break;
            }
        }
        let else_br = self
            .eat(&T::Else)
            .then(|| self.parse_pipe_level(true).map(bx))
            .transpose()?;
        self.expect(&T::End, "expected 'end' closing 'if'")?;
        Ok(ex(off, EK::If { branches, else_br }))
    }

    #[inline(never)]
    fn parse_reduce_or_foreach(&mut self, is_foreach: bool) -> PResult<Expr> {
        let off = self.cur_offset();
        self.bump();
        let source = self.parse_prec(PREC_COMMA)?;
        self.expect(&T::As, "expected 'as'")?;
        let patterns = self.parse_alt_patterns()?;
        self.expect(&T::LParen, "expected '('")?;
        let init = self.parse_pipe_level(true)?;
        self.expect(&T::Semi, "expected ';'")?;
        let update = self.parse_pipe_level(true)?;
        let extract = (is_foreach && self.eat(&T::Semi))
            .then(|| self.parse_pipe_level(true))
            .transpose()?;
        self.expect(&T::RParen, "expected ')'")?;
        Ok(ex(
            off,
            if is_foreach {
                EK::Foreach(Box::new(ForeachExpr {
                    source,
                    patterns,
                    init,
                    update,
                    extract,
                }))
            } else {
                EK::Reduce(Box::new((source, patterns, init, update)))
            },
        ))
    }

    fn parse_pattern(&mut self) -> PResult<Pattern> {
        self.with_depth(|p| match p.cur_kind().clone() {
            T::Var(v) => {
                p.bump();
                Ok(Pattern::Var(v))
            }
            T::LBracket => {
                p.bump();
                let pats = p.parse_sep(&T::Comma, &T::RBracket, Self::parse_pattern)?;
                p.expect(&T::RBracket, "expected ']' closing array pattern")?;
                if pats.is_empty() {
                    return Err(
                        p.err_cur(JqErrorKind::Syntax, "empty array pattern is not allowed")
                    );
                }
                Ok(Pattern::Array(pats))
            }
            T::LBrace => {
                p.bump();
                let entries =
                    p.parse_sep(&T::Comma, &T::RBrace, |p| match p.cur_kind().clone() {
                        T::Var(v) => {
                            p.bump();
                            let (var_binding, pat) = if p.eat(&T::Colon) {
                                (Some(v.clone()), p.parse_pattern()?)
                            } else {
                                (None, Pattern::Var(v.clone()))
                            };
                            Ok(ObjPatEntry {
                                key: ObjPatKey::Static(v),
                                var_binding,
                                pat,
                            })
                        }
                        T::LParen => {
                            let koff = p.cur_offset();
                            p.bump();
                            let ke = p.parse_pipe_level(true)?;
                            p.expect(&T::RParen, "expected ')' in dynamic pattern key")?;
                            if is_non_str_const(&ke.kind) {
                                return Err(p.err_at(
                                    koff,
                                    JqErrorKind::Syntax,
                                    "Cannot use non-string constant as pattern key",
                                ));
                            }
                            p.expect(&T::Colon, "expected ':' in object pattern")?;
                            Ok(ObjPatEntry {
                                key: ObjPatKey::Dynamic(bx(ke)),
                                var_binding: None,
                                pat: p.parse_pattern()?,
                            })
                        }
                        _ => {
                            let k = p.eat_static_key().ok_or_else(|| {
                                p.err_cur(
                                    JqErrorKind::Syntax,
                                    "expected key or $var in object pattern",
                                )
                            })?;
                            p.expect(&T::Colon, "expected ':' in object pattern")?;
                            Ok(ObjPatEntry {
                                key: ObjPatKey::Static(k),
                                var_binding: None,
                                pat: p.parse_pattern()?,
                            })
                        }
                    })?;
                p.expect(&T::RBrace, "expected '}' closing object pattern")?;
                if entries.is_empty() {
                    return Err(
                        p.err_cur(JqErrorKind::Syntax, "empty object pattern is not allowed")
                    );
                }
                Ok(Pattern::Object(entries))
            }
            _ => Err(p.err_cur(JqErrorKind::Syntax, "expected binding pattern")),
        })
    }
}

fn keyword_str(t: &T) -> Option<&'static str> {
    Some(match t {
        T::As => "as",
        T::Def => "def",
        T::If => "if",
        T::Then => "then",
        T::Elif => "elif",
        T::Else => "else",
        T::End => "end",
        T::And => "and",
        T::Or => "or",
        T::Reduce => "reduce",
        T::Foreach => "foreach",
        T::Try => "try",
        T::Catch => "catch",
        T::Label => "label",
        T::Break => "break",
        T::Import => "import",
        T::Include => "include",
        T::Module => "module",
        T::True => "true",
        T::False => "false",
        T::Null => "null",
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
    let nc = |msg: &str| JqError::at(src, file, off, JqErrorKind::Syntax, msg);
    match &e.kind {
        EK::Null => out.push_str("null"),
        EK::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        EK::Num(NumLit::Int(n)) => {
            let _ = write!(out, "{n}");
        }
        EK::Num(NumLit::BigInt(s)) => out.push_str(s),
        EK::Num(NumLit::Float(f)) if f.is_finite() => {
            let _ = write!(out, "{f}");
        }
        EK::Num(NumLit::Float(_)) => out.push_str("null"),
        EK::Neg(inner) => match &inner.kind {
            EK::Num(NumLit::Int(n)) => {
                let _ = write!(out, "{}", -i128::from(*n));
            }
            EK::Num(NumLit::Float(f)) => {
                let _ = write!(out, "{}", -*f);
            }
            _ => return Err(nc("Module metadata must be constant")),
        },
        EK::Str(s) => write_json_escaped(s, out),
        EK::Array(inner) => {
            out.push('[');
            if let Some(body) = inner {
                let mut items = Vec::new();
                flatten_comma(body, &mut items);
                for (i, it) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_const_json(it, out, src, file, off)?;
                }
            }
            out.push(']');
        }
        EK::Object(entries) => {
            out.push('{');
            for (i, ent) in entries.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                let k = match &ent.key {
                    ObjKey::Ident(s)
                    | ObjKey::Expr(Expr {
                        kind: EK::Str(s), ..
                    }) => s.as_str(),
                    _ => return Err(nc("Module metadata keys must be constant strings")),
                };
                write_json_escaped(k, out);
                out.push(':');
                let v = ent
                    .value
                    .as_ref()
                    .ok_or_else(|| nc("Module metadata must be constant"))?;
                write_const_json(v, out, src, file, off)?;
            }
            out.push('}');
        }
        _ => return Err(nc("Module metadata must be constant")),
    }
    Ok(())
}

#[inline]
fn is_postfix_start(t: &T) -> bool {
    matches!(
        t,
        T::Field(_)
            | T::FactField(_)
            | T::FactDynOpen
            | T::AttrField(_)
            | T::AttrDynOpen
            | T::Dot
            | T::LBracket
            | T::Question
    )
}

const PREC_COMMA: u8 = 1;
const PREC_ALT: u8 = 2;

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

fn binop_prec(tok: &T) -> Option<(u8, Assoc, BinKind)> {
    use {Assoc as A, BinKind as BK, JqBinOp as B, UpdateOp as U};
    Some(match tok {
        T::Comma => (1, A::Left, BK::Comma),
        T::Alt => (2, A::Right, BK::Alt),
        T::Assign => (3, A::Right, BK::Update(U::Assign)),
        T::UpdatePipe => (3, A::Right, BK::Update(U::Modify)),
        T::UpdateAdd => (3, A::Right, BK::Update(U::Add)),
        T::UpdateSub => (3, A::Right, BK::Update(U::Sub)),
        T::UpdateMul => (3, A::Right, BK::Update(U::Mul)),
        T::UpdateDiv => (3, A::Right, BK::Update(U::Div)),
        T::UpdateMod => (3, A::Right, BK::Update(U::Mod)),
        T::UpdateAlt => (3, A::Right, BK::Update(U::Alt)),
        T::Or => (4, A::Left, BK::Or),
        T::And => (5, A::Left, BK::And),
        T::Eq => (6, A::None, BK::Bin(B::Eq)),
        T::Ne => (6, A::None, BK::Bin(B::Ne)),
        T::Lt => (6, A::None, BK::Bin(B::Lt)),
        T::Le => (6, A::None, BK::Bin(B::Le)),
        T::Gt => (6, A::None, BK::Bin(B::Gt)),
        T::Ge => (6, A::None, BK::Bin(B::Ge)),
        T::Plus => (7, A::Left, BK::Bin(B::Add)),
        T::Minus => (7, A::Left, BK::Bin(B::Sub)),
        T::Star => (8, A::Left, BK::Bin(B::Mul)),
        T::Slash => (8, A::Left, BK::Bin(B::Div)),
        T::Percent => (8, A::Left, BK::Bin(B::Mod)),
        _ => return None,
    })
}

fn flatten_comma<'a>(root: &'a Expr, out: &mut Vec<&'a Expr>) {
    let mut stack = vec![root];
    while let Some(e) = stack.pop() {
        match &e.kind {
            EK::Comma(a, b) => {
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
