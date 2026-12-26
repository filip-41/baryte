//! Recursive-descent + Pratt parser for `sq` (`no_std + alloc`, zero `unsafe`).

#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::{vec, vec::Vec};

use super::ast::*;
use super::lex::{RawFStrPart, TokKind, Token, is_hard_keyword, tokenize};
use super::{SqError, SqErrorKind, SqWrapMode};

pub(crate) fn parse_program(
    src: &str,
    file: &str,
    max_depth: usize,
    wrap_mode: SqWrapMode,
) -> Result<Program, SqError> {
    Parser::init(src, file, 0, max_depth.max(8))?.parse_program_inner(wrap_mode)
}

fn parse_expr_fragment_at(
    src: &str,
    file: &str,
    depth: usize,
    max_depth: usize,
) -> Result<Expr, SqError> {
    let mut p = Parser::init(src, file, depth, max_depth)?;
    let expr = p.parse_expr()?;
    p.skip_semis();
    p.fail_if(!p.is_eof(), "unexpected trailing tokens in expression")?;
    Ok(expr)
}

struct Parser<'a> {
    src: &'a str,
    file: &'a str,
    tokens: Vec<Token>,
    pos: usize,
    depth: usize,
    max_depth: usize,
}

type Clauses = (Vec<ForClause>, Vec<OrderKey>, Option<Expr>, Option<Expr>);

impl<'a> Parser<'a> {
    fn init(src: &'a str, file: &'a str, depth: usize, max_depth: usize) -> Result<Self, SqError> {
        let tokens = tokenize(src, file, max_depth.saturating_sub(depth))?;
        Ok(mk!(Self, src, file, tokens, pos: 0, depth, max_depth))
    }

    fn peek(&self) -> &Token {
        &self.tokens[self.pos.min(self.tokens.len() - 1)]
    }

    fn peek_at(&self, d: usize) -> &Token {
        &self.tokens[(self.pos + d).min(self.tokens.len() - 1)]
    }

    fn sp(&self, start: usize) -> Span {
        Span::new(start, self.tokens[self.pos - 1].span.end)
    }

    fn ex(&self, start: usize, kind: ExprKind) -> Expr {
        Expr::new(kind, self.sp(start))
    }

    fn pat(&self, start: usize, kind: PatternKind) -> Pattern {
        mk!(Pattern, kind, span: self.sp(start))
    }

    fn is_eof(&self) -> bool {
        matches!(self.peek().kind, TokKind::Eof)
    }

    fn advance(&mut self) -> Token {
        let tok = self.peek().clone();
        self.pos = (self.pos + 1).min(self.tokens.len() - 1);
        tok
    }

    fn kw(&self) -> Option<&str> {
        match &self.peek().kind {
            TokKind::Ident(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn at_kw(&self, k: &str) -> bool {
        self.kw() == Some(k)
    }

    fn eat_kw(&mut self, k: &str) -> bool {
        self.at_kw(k).then(|| self.advance()).is_some()
    }

    fn eat_pair(&mut self, a: &str, b: &str) -> bool {
        let ok = self.at_kw(a) && matches!(&self.peek_at(1).kind, TokKind::Ident(s) if s == b);
        if ok {
            self.pos += 2;
        }
        ok
    }

    fn eat(&mut self, kind: &TokKind) -> bool {
        (&self.peek().kind == kind)
            .then(|| self.advance())
            .is_some()
    }

    fn need(&mut self, kind: TokKind) -> Result<Token, SqError> {
        if self.peek().kind == kind {
            return Ok(self.advance());
        }
        let sym = match kind {
            TokKind::LParen => "(",
            TokKind::RParen => ")",
            TokKind::LBracket => "[",
            TokKind::RBracket => "]",
            TokKind::LBrace => "{",
            TokKind::RBrace => "}",
            TokKind::Colon => ":",
            TokKind::Eq => "=",
            TokKind::Arrow => "->",
            _ => "token",
        };
        Err(self.err(format!("expected '{sym}'")))
    }

    fn exp_kw(&mut self, k: &str) -> Result<Span, SqError> {
        if self.at_kw(k) {
            Ok(self.advance().span)
        } else {
            Err(self.err(format!("expected '{k}'")))
        }
    }

    fn exp_ident(&mut self, allow_hard: bool) -> Result<(String, Span), SqError> {
        let TokKind::Ident(s) = &self.peek().kind else {
            return Err(self.err("expected identifier"));
        };
        if !allow_hard && is_hard_keyword(s) {
            return Err(self.err(format!("unexpected keyword '{s}'; expected identifier")));
        }
        let name = s.clone();
        Ok((name, self.advance().span))
    }

    fn exp_key(&mut self) -> Result<(String, Span), SqError> {
        match &self.peek().kind {
            TokKind::Ident(s) | TokKind::Str(s) => {
                let name = s.clone();
                Ok((name, self.advance().span))
            }
            _ => Err(self.err("expected field name or string key")),
        }
    }

    fn exp_str(&mut self, msg: &str) -> Result<(String, Span), SqError> {
        let tok = self.advance();
        match tok.kind {
            TokKind::Str(s) => Ok((s, tok.span)),
            _ => Err(self.serr(tok.span.start, msg)),
        }
    }

    fn req_adj(&self, op: &str) -> Result<(), SqError> {
        let m = format!("whitespace is not permitted after '{op}'");
        self.fail_if(!self.peek().adjacent, &m)
    }

    fn serr(&self, off: usize, msg: impl Into<String>) -> SqError {
        SqError::at(self.src, self.file, off, SqErrorKind::Syntax, msg)
    }

    fn err(&self, msg: impl Into<String>) -> SqError {
        self.serr(self.peek().span.start, msg)
    }

    fn fail_if(&self, bad: bool, msg: &str) -> Result<(), SqError> {
        if bad { Err(self.err(msg)) } else { Ok(()) }
    }

    fn with_depth<T>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<T, SqError>,
    ) -> Result<T, SqError> {
        self.depth += 1;
        if self.depth > self.max_depth {
            let (off, m) = (
                self.peek().span.start,
                "expression nesting depth limit exceeded",
            );
            return Err(SqError::at(self.src, self.file, off, SqErrorKind::Depth, m));
        }
        let r = f(self);
        self.depth -= 1;
        r
    }

    fn skip_semis(&mut self) {
        while self.eat(&TokKind::Semi) {}
    }

    fn stmt_sep(&mut self, allow_rbrace: bool) -> Result<(), SqError> {
        if self.eat(&TokKind::Semi) {
            self.skip_semis();
            return Ok(());
        }
        let ok = self.is_eof()
            || (allow_rbrace && self.peek().kind == TokKind::RBrace)
            || self.peek().newline_before;
        self.fail_if(!ok, "expected ';' or newline between statements")
    }

    fn comma_items<T>(
        &mut self,
        end: Option<&TokKind>,
        mut f: impl FnMut(&mut Self) -> Result<T, SqError>,
    ) -> Result<Vec<T>, SqError> {
        let mut out = Vec::new();
        while !self.is_eof() && end.is_none_or(|e| &self.peek().kind != e) {
            out.push(f(self)?);
            if !self.eat(&TokKind::Comma) {
                break;
            }
        }
        Ok(out)
    }

    fn opt_ty(&mut self) -> Result<Option<TypeExpr>, SqError> {
        self.eat(&TokKind::Colon)
            .then(|| self.parse_type_expr())
            .transpose()
    }

    fn opt_kw_expr(&mut self, k: &str) -> Result<Option<Expr>, SqError> {
        self.eat_kw(k).then(|| self.parse_expr()).transpose()
    }

    fn sub_expr(&self, src: &str, offset: usize) -> Result<Expr, SqError> {
        let next_depth = self.depth.saturating_add(4);
        if next_depth >= self.max_depth {
            return Err(SqError::at(
                self.src,
                self.file,
                offset,
                SqErrorKind::Depth,
                "expression nesting depth limit exceeded",
            ));
        }
        parse_expr_fragment_at(src, self.file, next_depth, self.max_depth).map_err(|mut e| {
            e.offset += offset;
            e
        })
    }

    fn let_parts(&mut self) -> Result<(Pattern, Option<TypeExpr>, Expr, usize), SqError> {
        let (pat, ty) = (self.parse_pattern(false)?, self.opt_ty()?);
        self.need(TokKind::Eq)?;
        let value = self.parse_expr()?;
        let end = value.span.end;
        Ok((pat, ty, value, end))
    }

    fn for_header(&mut self) -> Result<(Pattern, Expr, Option<Expr>), SqError> {
        let pat = self.parse_pattern(false)?;
        self.exp_kw("in")?;
        Ok((pat, self.parse_expr()?, self.opt_kw_expr("where")?))
    }

    fn parse_unwrapped<T>(
        &mut self,
        mut f: impl FnMut(&mut Self) -> Result<T, SqError>,
    ) -> Result<Vec<T>, SqError> {
        let mut out = Vec::new();
        while !self.is_eof() {
            out.push(f(self)?);
            self.stmt_sep(false)?;
        }
        Ok(out)
    }

    fn parse_program_inner(&mut self, wrap_mode: SqWrapMode) -> Result<Program, SqError> {
        self.skip_semis();
        let mut decls = Vec::new();
        while !self.is_eof() {
            let nxt = &self.peek_at(1).kind;
            let is_decl = match self.kw() {
                Some("import" | "include") => matches!(nxt, TokKind::Str(_)),
                Some("shape" | "source") => matches!(nxt, TokKind::Ident(_)),
                Some("input") => *nxt == TokKind::Colon,
                Some("let" | "def") => true,
                _ => false,
            };
            if !is_decl {
                break;
            }
            decls.push(self.parse_decl()?);
            self.skip_semis();
        }
        if self.is_eof() {
            self.fail_if(decls.is_empty(), "expected expression or program body")?;
            return Ok(mk!(Program, decls, body: ProgramBody::ShapeOnly));
        }
        let next_brace = self.peek_at(1).kind == TokKind::LBrace;
        let is_upd = self.kw().is_some_and(|k| {
            "set drop rename insert move append prepend merge for"
                .split(' ')
                .any(|v| v == k)
        });
        let body = if self.at_kw("update") && next_brace {
            self.advance();
            ProgramBody::Update(self.parse_stmt_block(true, Self::parse_update_item)?)
        } else if self.at_kw("check") && next_brace {
            self.advance();
            ProgramBody::Check(self.parse_stmt_block(false, Self::parse_check_item)?)
        } else if wrap_mode == SqWrapMode::Edit && is_upd {
            let items = self.parse_unwrapped(Self::parse_update_item)?;
            return Ok(mk!(Program, decls, body: ProgramBody::Update(items)));
        } else if wrap_mode == SqWrapMode::Check && self.starts_check_item() {
            let items = self.parse_unwrapped(Self::parse_check_item)?;
            return Ok(mk!(Program, decls, body: ProgramBody::Check(items)));
        } else if wrap_mode == SqWrapMode::Check {
            let cond = self.parse_expr()?;
            let r = mk!(CheckItem::Rule, is_warn: false, on_view: None, span: cond.span, cond, message: None);
            ProgramBody::Check(vec![r])
        } else {
            ProgramBody::Expr(self.parse_expr()?)
        };
        self.skip_semis();
        let m = "unexpected trailing tokens after program body";
        self.fail_if(!self.is_eof(), m)?;
        Ok(mk!(Program, decls, body))
    }

    fn starts_check_item(&self) -> bool {
        if matches!(self.kw(), Some("assert" | "warn")) {
            return true;
        }
        if !self.at_kw("for") {
            return false;
        }
        let mut depth = 0usize;
        for tok in &self.tokens[self.pos..] {
            match &tok.kind {
                TokKind::LBrace => depth += 1,
                TokKind::RBrace if depth <= 1 => return false,
                TokKind::RBrace => depth -= 1,
                TokKind::Ident(s) if depth >= 1 && matches!(s.as_str(), "assert" | "warn") => {
                    return true;
                }
                TokKind::Ident(s) if depth == 1 && s == "yield" => return false,
                _ => {}
            }
        }
        false
    }

    fn parse_decl(&mut self) -> Result<Decl, SqError> {
        use TokKind as T;
        let start = self.peek().span.start;
        let decl = if self.eat_kw("import") {
            let path = self.exp_str("expected module path string")?.0;
            self.exp_kw("as")?;
            let (alias, sp) = self.exp_ident(false)?;
            mk!(Decl::Import, path; alias; span: Span::new(start, sp.end))
        } else if self.eat_kw("include") {
            let (path, sp) = self.exp_str("expected include path string")?;
            mk!(Decl::Include, path; span: Span::new(start, sp.end))
        } else if self.eat_kw("shape") {
            let name = self.exp_ident(false)?.0;
            let (fields, open, end) = self.parse_shape_body()?;
            self.skip_semis();
            return Ok(Decl::Shape(
                mk!(ShapeDecl, name; fields; open; span: Span::new(start, end)),
            ));
        } else if self.at_kw("input") && self.peek_at(1).kind == T::Colon {
            self.pos += 2;
            let ty = self.parse_type_expr()?;
            mk!(Decl::InputType, ty; span: Span::new(start, self.peek().span.start))
        } else if self.eat_kw("source") {
            let (name, ty) = (self.exp_ident(false)?.0, self.opt_ty()?);
            self.need(T::Eq)?;
            let init = match &self.peek().kind {
                T::Str(_) => SourceInit::Path(self.exp_str("expected path")?.0),
                T::Ident(_) => {
                    let pname = self.exp_ident(false)?.0;
                    self.need(T::LParen)?;
                    let args = self.comma_items(Some(&T::RParen), Self::parse_expr)?;
                    self.need(T::RParen)?;
                    mk!(SourceInit::Provider, name: pname; args)
                }
                _ => return Err(self.err("expected file path string or provider call")),
            };
            let span = Span::new(start, self.peek().span.start);
            Decl::Source(mk!(SourceDecl, name; ty; init; span))
        } else if self.eat_kw("let") {
            let (pat, ty, value, end) = self.let_parts()?;
            mk!(Decl::Let, pat; ty; value; span: Span::new(start, end))
        } else if self.eat_kw("def") {
            let name = self.exp_ident(false)?.0;
            self.need(T::LParen)?;
            let params = self.comma_items(Some(&T::RParen), |p| {
                let (name, span) = p.exp_ident(false)?;
                Ok(mk!(DefParam, name; ty: p.opt_ty()?; span))
            })?;
            self.need(T::RParen)?;
            let ret_ty = self.opt_ty()?;
            self.need(T::Eq)?;
            let body = self.parse_expr()?;
            let span = Span::new(start, body.span.end);
            Decl::Def(mk!(DefDecl, name; params; ret_ty; span; body))
        } else {
            return Err(self.err("expected declaration"));
        };
        self.stmt_sep(false)?;
        Ok(decl)
    }

    fn parse_shape_body(&mut self) -> Result<(Vec<ShapeField>, bool, usize), SqError> {
        use TokKind as T;
        self.with_depth(|p| {
            p.need(T::LBrace)?;
            let (mut fields, mut open) = (Vec::new(), false);
            while p.peek().kind != T::RBrace && !p.is_eof() {
                if p.eat(&T::DotDotDot) {
                    open = true;
                    p.eat(&T::Comma);
                    break;
                }
                let (name, span) = p.exp_key()?;
                let optional = p.eat(&T::Question);
                p.need(T::Colon)?;
                fields.push(mk!(ShapeField, name, optional, ty: p.parse_type_expr()?, span));
                if !p.eat(&T::Comma) && !p.eat(&T::Semi) && !p.peek().newline_before {
                    break;
                }
            }
            Ok((fields, open, p.need(T::RBrace)?.span.end))
        })
    }

    fn parse_type_expr(&mut self) -> Result<TypeExpr, SqError> {
        self.with_depth(|p| {
            let first = p.parse_type_atom()?;
            if p.peek().kind != TokKind::Pipe {
                return Ok(first);
            }
            let mut arms = vec![first];
            while p.eat(&TokKind::Pipe) {
                arms.push(p.parse_type_atom()?);
            }
            Ok(TypeExpr::Union(arms))
        })
    }

    fn parse_type_atom(&mut self) -> Result<TypeExpr, SqError> {
        use PrimType as P;
        use TokKind as T;
        let mut base = match &self.peek().kind {
            T::LBracket => {
                self.advance();
                let elem = self.parse_type_expr()?;
                self.need(T::RBracket)?;
                TypeExpr::List(Box::new(elem))
            }
            T::LBrace if self.peek_at(1).kind == T::LBracket => {
                self.pos += 2;
                let k = self.parse_type_expr()?;
                let m = "map key type must be non-nullable 'string'";
                self.fail_if(k != TypeExpr::Prim(P::String), m)?;
                self.need(T::RBracket)?;
                self.need(T::Colon)?;
                let val = self.parse_type_expr()?;
                self.need(T::RBrace)?;
                TypeExpr::Map(Box::new(val))
            }
            T::LBrace => {
                let (fields, open, _) = self.parse_shape_body()?;
                mk!(TypeExpr::InlineObj, fields, open)
            }
            T::Ident(_) => {
                let name = self.exp_ident(false)?.0;
                if self.eat(&T::Dot) {
                    self.req_adj(".")?;
                    mk!(TypeExpr::Named, alias: Some(name), name: self.exp_ident(false)?.0)
                } else {
                    match name.as_str() {
                        "bool" => TypeExpr::Prim(P::Bool),
                        "int" => TypeExpr::Prim(P::Int),
                        "float" => TypeExpr::Prim(P::Float),
                        "number" => TypeExpr::Prim(P::Number),
                        "string" => TypeExpr::Prim(P::String),
                        "bytes" => TypeExpr::Prim(P::Bytes),
                        "date" => TypeExpr::Prim(P::Date),
                        "time" => TypeExpr::Prim(P::Time),
                        "datetime" => TypeExpr::Prim(P::DateTime),
                        "any" => TypeExpr::Any,
                        "seq" => TypeExpr::Seq,
                        _ => mk!(TypeExpr::Named, alias: None; name),
                    }
                }
            }
            _ => return Err(self.err("expected type expression")),
        };
        if self.eat(&T::Question) {
            base = TypeExpr::Nullable(Box::new(base));
        }
        Ok(base)
    }

    fn parse_expr(&mut self) -> Result<Expr, SqError> {
        self.with_depth(|p| {
            if p.at_kw("if") {
                p.parse_if_expr()
            } else if let Some(lam) = p.try_parse_lambda()? {
                Ok(lam)
            } else {
                p.parse_prec(1)
            }
        })
    }

    fn try_parse_lambda(&mut self) -> Result<Option<Expr>, SqError> {
        let (save, start) = (self.pos, self.peek().span.start);
        if let TokKind::Ident(name) = &self.peek().kind
            && !is_hard_keyword(name)
            && self.peek_at(1).kind == TokKind::Arrow
        {
            let params = vec![name.clone()];
            self.pos += 2;
            let body = Box::new(self.parse_expr()?);
            return Ok(Some(self.ex(start, mk!(ExprKind::Lambda, params, body))));
        }
        if self.eat(&TokKind::LParen) {
            let (mut params, mut ok) = (Vec::new(), true);
            while self.peek().kind != TokKind::RParen {
                if let TokKind::Ident(s) = &self.peek().kind
                    && !is_hard_keyword(s)
                {
                    params.push(s.clone());
                    self.advance();
                    if !self.eat(&TokKind::Comma) {
                        break;
                    }
                } else {
                    ok = false;
                    break;
                }
            }
            if ok && self.eat(&TokKind::RParen) && self.eat(&TokKind::Arrow) {
                let body = Box::new(self.parse_expr()?);
                return Ok(Some(self.ex(start, mk!(ExprKind::Lambda, params, body))));
            }
            self.pos = save;
        }
        Ok(None)
    }

    fn parse_if_expr(&mut self) -> Result<Expr, SqError> {
        let start = self.exp_kw("if")?.start;
        let mut branches = Vec::new();
        loop {
            let c = self.parse_expr()?;
            self.exp_kw("then")?;
            branches.push((c, self.parse_expr()?));
            if !self.eat_kw("elif") {
                break;
            }
        }
        let else_br = self.opt_kw_expr("else")?.map(Box::new);
        Ok(self.ex(start, mk!(ExprKind::If, branches, else_br)))
    }

    fn peek_binop(&self) -> Option<(BinOp, u8, usize)> {
        use TokKind as T;
        match &self.peek().kind {
            T::Ident(s) => match s.as_str() {
                "or" => Some((BinOp::Or, 1, 1)),
                "and" => Some((BinOp::And, 2, 1)),
                "in" => Some((BinOp::In, 4, 1)),
                "same" => Some((BinOp::Same, 4, 1)),
                "is" => Some((BinOp::Is, 4, 1)),
                "not" if matches!(&self.peek_at(1).kind, T::Ident(x) if x == "in") => {
                    Some((BinOp::NotIn, 4, 2))
                }
                _ => None,
            },
            T::EqEq => Some((BinOp::Eq, 4, 1)),
            T::BangEq => Some((BinOp::Ne, 4, 1)),
            T::Lt => Some((BinOp::Lt, 4, 1)),
            T::Le => Some((BinOp::Le, 4, 1)),
            T::Gt => Some((BinOp::Gt, 4, 1)),
            T::Ge => Some((BinOp::Ge, 4, 1)),
            T::QQ => Some((BinOp::Coalesce, 6, 1)),
            T::Plus => Some((BinOp::Add, 7, 1)),
            T::Minus => Some((BinOp::Sub, 7, 1)),
            T::Star => Some((BinOp::Mul, 8, 1)),
            T::Slash => Some((BinOp::Div, 8, 1)),
            T::Percent => Some((BinOp::Mod, 8, 1)),
            _ => None,
        }
    }

    fn parse_prec(&mut self, min_prec: u8) -> Result<Expr, SqError> {
        let mut lhs = if min_prec <= 3 && self.at_kw("not") {
            let start = self.advance().span.start;
            let expr = Box::new(self.parse_prec(3)?);
            self.ex(start, mk!(ExprKind::Unary, op: UnaryOp::Not, expr))
        } else if self.eat(&TokKind::Minus) {
            let start = self.tokens[self.pos - 1].span.start;
            let expr = Box::new(self.parse_prec(9)?);
            self.ex(start, mk!(ExprKind::Unary, op: UnaryOp::Neg, expr))
        } else {
            self.parse_postfix_expr()?
        };
        loop {
            if min_prec <= 5 && self.eat_kw("with") {
                lhs = self.parse_with_tail(lhs)?;
                continue;
            }
            let Some((op, prec, ntok)) = self.peek_binop().filter(|&(_, p, _)| p >= min_prec)
            else {
                break;
            };
            for _ in 0..ntok {
                self.advance();
            }
            let rhs = self.parse_prec(prec + 1)?;
            let bad = prec == 4
                && self
                    .peek_binop()
                    .is_some_and(|(o, p, _)| p == 4 && !matches!(o, BinOp::In | BinOp::NotIn));
            let m = "comparison operators are non-associative; parenthesize or use 'and'";
            self.fail_if(bad, m)?;
            let sp = Span::new(lhs.span.start, rhs.span.end);
            lhs = Expr::new(
                mk!(ExprKind::Binary, op, lhs: Box::new(lhs), rhs: Box::new(rhs)),
                sp,
            );
        }
        Ok(lhs)
    }

    fn parse_with_tail(&mut self, lhs: Expr) -> Result<Expr, SqError> {
        use TokKind as T;
        let start = lhs.span.start;
        self.need(T::LBrace)?;
        let entries = self.comma_items(Some(&T::RBrace), |p| {
            let es = p.peek().span.start;
            let is_attr = if p.eat(&T::At) {
                false
            } else if p.eat(&T::Amp) {
                true
            } else {
                return Err(p.err("expected '@fact' or '&attr' key inside 'with { ... }'"));
            };
            let name = p.exp_key()?.0;
            p.need(T::Colon)?;
            let value = p.parse_expr()?;
            Ok(mk!(FactEntry, name, is_attr, span: Span::new(es, value.span.end), value))
        })?;
        self.need(T::RBrace)?;
        Ok(self.ex(
            start,
            mk!(ExprKind::WithFacts, base: Box::new(lhs), entries),
        ))
    }

    fn parse_postfix_expr(&mut self) -> Result<Expr, SqError> {
        use ExprKind as EK;
        use TokKind as T;
        let (mut expr, bx) = (self.parse_primary_expr()?, Box::new);
        loop {
            if self.peek().newline_before
                && matches!(self.peek().kind, T::LBracket | T::LParen | T::LBrace)
            {
                break;
            }
            let start = expr.span.start;
            match self.peek().kind {
                T::Dot | T::QDot => {
                    let optional = self.advance().kind == T::QDot;
                    self.req_adj(".")?;
                    let name = self.exp_ident(true)?.0;
                    expr = self.ex(start, mk!(EK::Field, base: bx(expr), name, optional));
                }
                T::DotAt | T::DotAmp => {
                    let is_attr = self.advance().kind == T::DotAmp;
                    self.req_adj(".@/.&")?;
                    let name = self.exp_key()?.0;
                    expr = self.ex(start, mk!(EK::FactStep, base: bx(expr), name, is_attr));
                }
                T::LBracket | T::QBracket => {
                    let optional = self.advance().kind == T::QBracket;
                    if !optional
                        && self.peek().kind == T::Star
                        && self.peek_at(1).kind == T::RBracket
                    {
                        self.pos += 2;
                        expr = self.ex(start, EK::ProjectAll(bx(expr)));
                        continue;
                    }
                    let lo = (self.peek().kind != T::Colon)
                        .then(|| self.parse_expr())
                        .transpose()?;
                    let kind = if self.eat(&T::Colon) {
                        let hi = (self.peek().kind != T::RBracket)
                            .then(|| self.parse_expr().map(bx))
                            .transpose()?;
                        self.need(T::RBracket)?;
                        mk!(EK::Slice, base: bx(expr); lo: lo.map(bx); hi; optional)
                    } else {
                        self.need(T::RBracket)?;
                        mk!(EK::Index, base: bx(expr); index: bx(lo.unwrap()); optional)
                    };
                    expr = self.ex(start, kind);
                }
                T::LParen => {
                    self.advance();
                    let args = self.comma_items(Some(&T::RParen), Self::parse_expr)?;
                    self.need(T::RParen)?;
                    let ign = if self.eat_pair("ignore", "nulls") {
                        Some(true)
                    } else if self.eat_pair("respect", "nulls") {
                        Some(false)
                    } else {
                        None
                    };
                    if self.at_kw("over") && self.peek_at(1).kind == T::LParen {
                        let EK::Ident(func) = expr.kind else {
                            return Err(self.err("'over (...)' requires a window function name"));
                        };
                        self.advance();
                        let w = self.parse_window_over(func, args, ign.unwrap_or(false), start)?;
                        expr = self.ex(start, EK::Window(Box::new(w)));
                        continue;
                    }
                    self.fail_if(
                        ign.is_some(),
                        "expected 'over (...)' after ignore/respect nulls",
                    )?;
                    expr = self.ex(start, mk!(EK::Call, callee: bx(expr); args));
                }
                _ if self.at_kw("update") && self.peek_at(1).kind == T::LBrace => {
                    self.advance();
                    let items = self.parse_stmt_block(true, Self::parse_update_item)?;
                    expr = self.ex(start, mk!(EK::DocUpdate, target: bx(expr), items));
                }
                _ => break,
            }
        }
        Ok(expr)
    }

    fn try_eat_lit(&mut self) -> Option<(Literal, Span)> {
        let lit = match &self.peek().kind {
            TokKind::Int(v) => Literal::Int(*v),
            TokKind::BigInt(s) => Literal::BigInt(s.clone()),
            TokKind::Float(f) => Literal::Float(*f),
            TokKind::Str(s) => Literal::Str(s.clone()),
            TokKind::Ident(s) => match s.as_str() {
                "null" => Literal::Null,
                "absent" => Literal::Absent,
                "true" => Literal::Bool(true),
                "false" => Literal::Bool(false),
                _ => return None,
            },
            _ => return None,
        };
        Some((lit, self.advance().span))
    }

    fn try_eat_pat_lit(&mut self) -> Result<Option<(PatternLit, Span)>, SqError> {
        let tok = self.peek().clone();
        let pl = match tok.kind {
            TokKind::Regex { body, flags } => {
                mk!(PatternLit::Regex, source: body, flags, typed_captures: Vec::new())
            }
            TokKind::Glob(body) => PatternLit::Glob(body),
            TokKind::Peg { body, raw } => mk!(PatternLit::Peg, source: body, raw),
            TokKind::StructPatPrefix => {
                self.advance();
                let pat = self.parse_struct_pattern_body(tok.span.start)?;
                let sp = pat.span;
                return Ok(Some((PatternLit::Struct(Box::new(pat)), sp)));
            }
            _ => return Ok(None),
        };
        self.advance();
        Ok(Some((pl, tok.span)))
    }

    fn parse_primary_expr(&mut self) -> Result<Expr, SqError> {
        use ExprKind as EK;
        use TokKind as T;
        if let Some((lit, sp)) = self.try_eat_lit() {
            return Ok(Expr::new(EK::Lit(lit), sp));
        }
        if let Some((pl, sp)) = self.try_eat_pat_lit()? {
            return Ok(Expr::new(EK::PatternLit(pl), sp));
        }
        let tok = self.peek().clone();
        let start = tok.span.start;
        match tok.kind {
            T::FStr(raw_parts) => {
                self.advance();
                let mut parts = Vec::with_capacity(raw_parts.len());
                for rp in raw_parts {
                    parts.push(match rp {
                        RawFStrPart::Lit(s) => FStrPart::Lit(s),
                        RawFStrPart::Expr { src, offset } => {
                            FStrPart::Expr(self.sub_expr(&src, offset)?)
                        }
                    });
                }
                Ok(Expr::new(EK::FStr(parts), tok.span))
            }
            T::Embed {
                lang,
                target,
                target_offset,
                mode,
                raw,
                body,
            } => {
                self.advance();
                let target = target
                    .filter(|s| !s.is_empty())
                    .map(|s| self.sub_expr(&s, target_offset).map(Box::new))
                    .transpose()?;
                let emb = mk!(EmbedExpr, lang, target, mode, raw, body, span: tok.span);
                Ok(Expr::new(EK::Embed(emb), tok.span))
            }
            T::LParen => {
                self.advance();
                let inner = self.parse_expr()?;
                self.need(T::RParen)?;
                Ok(self.ex(start, inner.kind))
            }
            T::LBracket => {
                self.advance();
                let items = self.comma_items(Some(&T::RBracket), |p| {
                    let sp = p.eat(&T::DotDotDot);
                    let e = p.parse_expr()?;
                    Ok(if sp {
                        ArrayItem::Spread(e)
                    } else {
                        ArrayItem::Elem(e)
                    })
                })?;
                self.need(T::RBracket)?;
                Ok(self.ex(start, EK::Array(items)))
            }
            T::LBrace => self.parse_object_lit(),
            T::Ident(ref s) => match s.as_str() {
                "for" | "group" | "match" => {
                    let kind = match s.as_str() {
                        "for" => EK::For(Box::new(self.parse_for_block()?)),
                        "group" => EK::Group(Box::new(self.parse_group_block(false)?)),
                        _ => EK::Match(Box::new(self.parse_match_expr()?)),
                    };
                    Ok(self.ex(start, kind))
                }
                _ if is_hard_keyword(s) && s != "input" => {
                    Err(self.err(format!("unexpected keyword '{s}' in expression")))
                }
                _ => {
                    self.advance();
                    Ok(Expr::new(EK::Ident(s.clone()), tok.span))
                }
            },
            _ => Err(self.err("expected expression")),
        }
    }

    fn parse_object_lit(&mut self) -> Result<Expr, SqError> {
        use TokKind as T;
        let start = self.need(T::LBrace)?.span.start;
        let items = self.comma_items(Some(&T::RBrace), |p| {
            if p.eat(&T::DotDotDot) {
                return Ok(ObjectItem::Spread(p.parse_expr()?));
            }
            if p.eat(&T::LBracket) {
                let key = p.parse_expr()?;
                p.need(T::RBracket)?;
                p.need(T::Colon)?;
                return Ok(mk!(ObjectItem::Computed, key, value: p.parse_expr()?));
            }
            if matches!(p.peek().kind, T::Str(_) | T::Ident(_)) && p.peek_at(1).kind == T::Colon {
                let key = p.exp_key()?.0;
                p.advance();
                return Ok(mk!(ObjectItem::KeyVal, key, value: p.parse_expr()?));
            }
            let expr = p.parse_postfix_expr()?;
            let key = match &expr.kind {
                ExprKind::Ident(n) | ExprKind::Field { name: n, .. } => n.clone(),
                _ => {
                    let m = "expected 'key: value', ident, or 'obj.field'";
                    return Err(p.serr(expr.span.start, m));
                }
            };
            Ok(mk!(ObjectItem::KeyVal, key; value: expr))
        })?;
        self.need(T::RBrace)?;
        Ok(self.ex(start, ExprKind::Object(items)))
    }

    fn parse_query_clauses(&mut self, allow_join: bool) -> Result<Clauses, SqError> {
        let (mut clauses, mut order_by, mut limit, mut offset) =
            (Vec::new(), Vec::new(), None, None);
        let (mut saw_ord, mut saw_lim, mut saw_off) = (false, false, false);
        let ord_err = "clause cannot appear after order by / limit / offset";
        loop {
            self.skip_semis();
            let (after_ord, cs) = (saw_ord || saw_lim || saw_off, self.peek().span.start);
            let join_k = allow_join.then(|| self.peek_join_kw()).flatten();
            if self.eat_kw("let") {
                self.fail_if(after_ord, ord_err)?;
                let (pat, ty, value, ce) = self.let_parts()?;
                clauses.push(mk!(ForClause::Let, pat, ty, value, span: Span::new(cs, ce)));
            } else if self.eat_kw("where") {
                self.fail_if(after_ord, ord_err)?;
                let cond = self.parse_expr()?;
                clauses.push(mk!(ForClause::Where, span: Span::new(cs, cond.span.end), cond));
            } else if let Some(kind) = join_k {
                self.fail_if(after_ord, ord_err)?;
                self.advance();
                let pat = self.parse_pattern(false)?;
                self.exp_kw("in")?;
                let source = self.parse_expr()?;
                self.exp_kw("on")?;
                let on = self.parse_expr()?;
                clauses.push(mk!(ForClause::Join, kind, pat, source, on, span: self.sp(cs)));
            } else if self.eat_pair("order", "by") {
                self.fail_if(after_ord, "duplicate or out-of-order 'order by' clause")?;
                saw_ord = true;
                order_by = self.parse_order_keys()?;
            } else if self.eat_kw("limit") {
                let m = "'limit' must precede 'offset' and appear once";
                self.fail_if(saw_lim || saw_off, m)?;
                saw_lim = true;
                limit = Some(self.parse_expr()?);
            } else if self.eat_kw("offset") {
                self.fail_if(saw_off, "duplicate 'offset' clause")?;
                saw_off = true;
                offset = Some(self.parse_expr()?);
            } else {
                break;
            }
            self.stmt_sep(true)?;
        }
        Ok((clauses, order_by, limit, offset))
    }

    fn parse_for_block(&mut self) -> Result<ForBlock, SqError> {
        self.with_depth(|p| {
            let start = p.exp_kw("for")?.start;
            let (pat, source, header_where) = p.for_header()?;
            p.need(TokKind::LBrace)?;
            let (clauses, order_by, limit, offset) = p.parse_query_clauses(true)?;
            let terminal = if p.eat_kw("yield") {
                ForTerminal::Yield(p.parse_expr()?)
            } else if p.at_kw("for") {
                ForTerminal::For(Box::new(p.parse_for_block()?))
            } else if p.at_kw("group") {
                ForTerminal::Group(Box::new(p.parse_group_block(true)?))
            } else {
                return Err(p.err("expected clause or 'yield' in for block"));
            };
            p.skip_semis();
            p.need(TokKind::RBrace)?;
            let span = p.sp(start);
            Ok(mk!(ForBlock, pat; source; header_where; clauses; order_by; limit; offset; terminal; span))
        })
    }

    fn peek_join_kw(&self) -> Option<JoinKind> {
        match self.kw()? {
            "join" => Some(JoinKind::Inner),
            "left_join" => Some(JoinKind::Left),
            "right_join" => Some(JoinKind::Right),
            "full_join" => Some(JoinKind::Full),
            "semi_join" => Some(JoinKind::Semi),
            "anti_join" => Some(JoinKind::Anti),
            _ => None,
        }
    }

    fn parse_order_keys(&mut self) -> Result<Vec<OrderKey>, SqError> {
        self.comma_items(None, |p| {
            let expr = p.parse_expr()?;
            let desc = p.eat_kw("desc") || {
                p.eat_kw("asc");
                false
            };
            let nulls_first = if !p.eat_kw("nulls") {
                None
            } else if p.eat_kw("first") {
                Some(true)
            } else if p.eat_kw("last") {
                Some(false)
            } else {
                return Err(p.err("expected 'first' or 'last' after 'nulls'"));
            };
            Ok(mk!(OrderKey, expr; desc; nulls_first))
        })
    }

    fn parse_group_block(&mut self, nested: bool) -> Result<GroupBlock, SqError> {
        self.with_depth(|p| {
            let start = p.exp_kw("group")?.start;
            let (source, nested_item) = if nested {
                let it = (!p.at_kw("by") && !p.at_kw("into"))
                    .then(|| p.parse_expr())
                    .transpose()?;
                (None, it)
            } else {
                let pat = p.parse_pattern(false)?;
                p.exp_kw("in")?;
                (Some((pat, p.parse_expr()?)), None)
            };
            let by = if p.eat_kw("by") {
                p.parse_group_by_mode()?
            } else {
                GroupByMode::Plain(Vec::new())
            };
            p.exp_kw("into")?;
            let (into_name, header_where) = (p.exp_ident(false)?.0, p.opt_kw_expr("where")?);
            p.need(TokKind::LBrace)?;
            let (clauses, order_by, limit, offset) = p.parse_query_clauses(false)?;
            p.exp_kw("yield")?;
            let yield_expr = p.parse_expr()?;
            p.skip_semis();
            p.need(TokKind::RBrace)?;
            let span = p.sp(start);
            Ok(mk!(GroupBlock, source; nested_item; by; into_name; header_where; clauses; order_by; limit; offset; yield_expr; span))
        })
    }

    fn parse_group_by_mode(&mut self) -> Result<GroupByMode, SqError> {
        use TokKind as T;
        if matches!(self.kw(), Some("rollup" | "cube")) && self.peek_at(1).kind == T::LParen {
            let is_cube = self.at_kw("cube");
            self.pos += 2;
            let keys = self.comma_items(Some(&T::RParen), Self::parse_one_group_key)?;
            self.need(T::RParen)?;
            return Ok(if is_cube {
                GroupByMode::Cube(keys)
            } else {
                GroupByMode::Rollup(keys)
            });
        }
        if self.at_kw("grouping_sets") && self.peek_at(1).kind == T::LParen {
            self.pos += 2;
            let (mut keys, mut sets): (Vec<GroupKey>, Vec<Vec<usize>>) = (Vec::new(), Vec::new());
            self.comma_items(Some(&T::RParen), |p| {
                p.need(T::LParen)?;
                let mut cur = Vec::new();
                for gk in p.comma_items(Some(&T::RParen), Self::parse_one_group_key)? {
                    let pos = keys.iter().position(|k| {
                        (k.alias.is_some() && k.alias == gk.alias) || k.expr == gk.expr
                    });
                    let idx = pos.unwrap_or_else(|| {
                        keys.push(gk);
                        keys.len() - 1
                    });
                    if !cur.contains(&idx) {
                        cur.push(idx);
                    }
                }
                p.need(T::RParen)?;
                sets.push(cur);
                Ok(())
            })?;
            self.need(T::RParen)?;
            return Ok(mk!(GroupByMode::GroupingSets, keys, sets));
        }
        Ok(GroupByMode::Plain(
            self.comma_items(None, Self::parse_one_group_key)?,
        ))
    }

    fn parse_one_group_key(&mut self) -> Result<GroupKey, SqError> {
        let start = self.peek().span.start;
        let (alias, expr) = if matches!(self.peek().kind, TokKind::Ident(_))
            && self.peek_at(1).kind == TokKind::Eq
        {
            let a = self.exp_ident(false)?.0;
            self.advance();
            (Some(a), self.parse_expr()?)
        } else {
            let e = self.parse_expr()?;
            let a = match &e.kind {
                ExprKind::Ident(n) | ExprKind::Field { name: n, .. } => Some(n.clone()),
                _ => None,
            };
            (a, e)
        };
        Ok(mk!(GroupKey, span: Span::new(start, expr.span.end), alias, expr))
    }

    fn parse_window_over(
        &mut self,
        func: String,
        args: Vec<Expr>,
        ignore_nulls: bool,
        start: usize,
    ) -> Result<WindowExpr, SqError> {
        use FrameExclude as E;
        self.need(TokKind::LParen)?;
        let partition_by = if self.eat_pair("partition", "by") {
            self.comma_items(None, Self::parse_expr)?
        } else {
            Vec::new()
        };
        let order_by = if self.eat_pair("order", "by") {
            self.parse_order_keys()?
        } else {
            Vec::new()
        };
        let unit = match self.kw() {
            Some("rows") => Some(FrameKind::Rows),
            Some("range") => Some(FrameKind::Range),
            Some("groups") => Some(FrameKind::Groups),
            _ => None,
        };
        let frame = if let Some(unit) = unit {
            self.advance();
            let (fs, fe) = if self.eat_kw("between") {
                let s = self.parse_frame_bound()?;
                self.exp_kw("and")?;
                (s, self.parse_frame_bound()?)
            } else {
                (self.parse_frame_bound()?, FrameBound::CurrentRow)
            };
            let exclude = if !self.eat_kw("exclude") || self.eat_pair("no", "others") {
                E::NoOthers
            } else if self.eat_pair("current", "row") {
                E::CurrentRow
            } else if self.eat_kw("group") {
                E::Group
            } else if self.eat_kw("ties") {
                E::Ties
            } else {
                return Err(self.err("expected frame exclude mode"));
            };
            Some(WindowFrame::new(unit, fs, fe).with_exclude(exclude))
        } else {
            None
        };
        self.need(TokKind::RParen)?;
        let span = self.sp(start);
        Ok(mk!(WindowExpr, func; args; ignore_nulls; partition_by; order_by; frame; span))
    }

    fn parse_frame_bound(&mut self) -> Result<FrameBound, SqError> {
        use FrameBound as B;
        if self.eat_pair("current", "row") {
            return Ok(B::CurrentRow);
        }
        let unb = self.eat_kw("unbounded");
        let n = if unb {
            0
        } else if let TokKind::Int(v) = self.peek().kind
            && v >= 0
        {
            self.advance();
            v
        } else {
            return Err(self.err("expected non-negative integer frame offset"));
        };
        match (self.eat_kw("preceding"), unb) {
            (true, true) => Ok(B::UnboundedPreceding),
            (true, false) => Ok(B::Preceding(n)),
            (false, true) if self.eat_kw("following") => Ok(B::UnboundedFollowing),
            (false, false) if self.eat_kw("following") => Ok(B::Following(n)),
            _ => Err(self.err("expected 'preceding' or 'following'")),
        }
    }

    fn parse_match_expr(&mut self) -> Result<MatchExpr, SqError> {
        self.with_depth(|p| {
            let start = p.exp_kw("match")?.start;
            let subject = p.parse_expr()?;
            p.need(TokKind::LBrace)?;
            let arms = p.comma_items(Some(&TokKind::RBrace), |p| {
                let astart = p.peek().span.start;
                let (pat, guard) = (p.parse_pattern(true)?, p.opt_kw_expr("if")?);
                p.need(TokKind::Arrow)?;
                let body = p.parse_expr()?;
                Ok(mk!(MatchArm, span: Span::new(astart, body.span.end), pat, guard, body))
            })?;
            p.need(TokKind::RBrace)?;
            Ok(mk!(MatchExpr, subject, arms, span: p.sp(start)))
        })
    }

    fn parse_pattern(&mut self, allow_or: bool) -> Result<Pattern, SqError> {
        self.with_depth(|p| {
            let first = p.parse_pattern_atom()?;
            if !allow_or || !p.at_kw("or") {
                return Ok(first);
            }
            let start = first.span.start;
            let mut alts = vec![first];
            while p.eat_kw("or") {
                alts.push(p.parse_pattern_atom()?);
            }
            Ok(p.pat(start, PatternKind::Or(alts)))
        })
    }

    fn parse_struct_pattern_body(&mut self, start: usize) -> Result<Pattern, SqError> {
        use TokKind as T;
        let is_fields = (matches!(self.peek().kind, T::Ident(_) | T::Str(_))
            && self.peek_at(1).kind == T::Colon)
            || matches!(self.peek().kind, T::DotDotDot | T::RBrace);
        if is_fields {
            let (fields, rest) = self.parse_pat_list(T::RBrace, Self::parse_obj_pat_field)?;
            return Ok(self.pat(start, mk!(PatternKind::Object, fields, rest)));
        }
        let inner = self.parse_pattern(true)?;
        self.need(T::RBrace)?;
        Ok(self.pat(start, inner.kind))
    }

    #[allow(clippy::type_complexity)]
    fn parse_pat_list<T>(
        &mut self,
        close: TokKind,
        mut f: impl FnMut(&mut Self) -> Result<T, SqError>,
    ) -> Result<(Vec<T>, Option<Option<String>>), SqError> {
        let (mut items, mut rest) = (Vec::new(), None);
        while self.peek().kind != close && !self.is_eof() {
            if self.eat(&TokKind::DotDotDot) {
                let bind = if let TokKind::Ident(s) = &self.peek().kind {
                    let s = s.clone();
                    self.advance();
                    (s != "_").then_some(s)
                } else {
                    None
                };
                rest = Some(bind);
                self.eat(&TokKind::Comma);
                break;
            }
            items.push(f(self)?);
            if !self.eat(&TokKind::Comma) {
                break;
            }
        }
        self.need(close)?;
        Ok((items, rest))
    }

    fn parse_obj_pat_field(&mut self) -> Result<(String, Pattern), SqError> {
        let (key, span) = self.exp_key()?;
        let pat = if self.eat(&TokKind::Colon) {
            self.parse_pattern(false)?
        } else {
            mk!(Pattern, kind: PatternKind::Bind(key.clone()), span)
        };
        Ok((key, pat))
    }

    fn parse_pattern_atom(&mut self) -> Result<Pattern, SqError> {
        use PatternKind as PK;
        use TokKind as T;
        if self.at_kw("absent") {
            return Ok(mk!(Pattern, kind: PK::Absent, span: self.advance().span));
        }
        if let Some((lit, span)) = self.try_eat_lit() {
            return Ok(mk!(Pattern, kind: PK::Lit(lit), span));
        }
        if let Some((pl, span)) = self.try_eat_pat_lit()? {
            return match pl {
                PatternLit::Struct(inner) => Ok(*inner),
                other => Ok(mk!(Pattern, kind: PK::PatLit(other), span)),
            };
        }
        let start = self.peek().span.start;
        match &self.peek().kind {
            T::Minus => {
                self.advance();
                let lit = match self.advance().kind {
                    T::Int(v) => Literal::Int(v.wrapping_neg()),
                    T::Float(f) => Literal::Float(-f),
                    _ => return Err(self.err("expected numeric literal after '-' in pattern")),
                };
                Ok(self.pat(start, PK::Lit(lit)))
            }
            T::LBracket => {
                self.advance();
                let (items, rest) = self.parse_pat_list(T::RBracket, |p| p.parse_pattern(false))?;
                Ok(self.pat(start, mk!(PK::Array, items; rest)))
            }
            T::LBrace => {
                self.advance();
                let (fields, rest) = self.parse_pat_list(T::RBrace, Self::parse_obj_pat_field)?;
                Ok(self.pat(start, mk!(PK::Object, fields; rest)))
            }
            T::Ident(s) => {
                let kind = match s.as_str() {
                    "_" => PK::Wildcard,
                    _ if is_hard_keyword(s) => {
                        return Err(self.err(format!("unexpected keyword '{s}' in pattern")));
                    }
                    _ => PK::Bind(s.clone()),
                };
                Ok(mk!(Pattern, kind; span: self.advance().span))
            }
            _ => Err(self.err("expected pattern")),
        }
    }

    fn parse_stmt_block<T>(
        &mut self,
        check_lead_order: bool,
        mut parse_item: impl FnMut(&mut Self) -> Result<T, SqError>,
    ) -> Result<Vec<T>, SqError> {
        self.with_depth(|p| {
            p.need(TokKind::LBrace)?;
            p.skip_semis();
            let (mut items, mut saw_verb) = (Vec::new(), false);
            while p.peek().kind != TokKind::RBrace && !p.is_eof() {
                if check_lead_order {
                    let is_lead = matches!(p.kw(), Some("let" | "where"));
                    let m = "'let' and 'where' must precede update verbs";
                    p.fail_if(is_lead && saw_verb, m)?;
                    saw_verb |= !is_lead;
                }
                items.push(parse_item(p)?);
                p.stmt_sep(true)?;
            }
            p.need(TokKind::RBrace)?;
            Ok(items)
        })
    }

    fn parse_rel_pos(&mut self) -> Result<RelPos, SqError> {
        if self.eat_kw("before") {
            Ok(RelPos::Before)
        } else if self.eat_kw("after") {
            Ok(RelPos::After)
        } else {
            Err(self.err("expected 'before' or 'after'"))
        }
    }

    fn lvalue_eq_expr(&mut self) -> Result<(LValue, Expr, usize), SqError> {
        let target = self.parse_lvalue()?;
        self.need(TokKind::Eq)?;
        let value = self.parse_expr()?;
        let end = value.span.end;
        Ok((target, value, end))
    }

    fn parse_update_item(&mut self) -> Result<UpdateItem, SqError> {
        use UpdateItem as U;
        let start = self.peek().span.start;
        if self.eat_kw("let") {
            let (pat, ty, value, end) = self.let_parts()?;
            Ok(mk!(U::Let, pat, ty, value, span: Span::new(start, end)))
        } else if self.eat_kw("where") {
            let cond = self.parse_expr()?;
            Ok(mk!(U::Where, span: Span::new(start, cond.span.end), cond))
        } else if self.eat_kw("for") {
            let (pat, source, header_where) = self.for_header()?;
            let items = self.parse_stmt_block(true, Self::parse_update_item)?;
            Ok(mk!(U::For, pat, source, header_where, items, span: self.sp(start)))
        } else if self.eat_kw("set") {
            let optional = self.eat(&TokKind::Question);
            let (target, value, end) = self.lvalue_eq_expr()?;
            Ok(mk!(U::Set, optional, target, value, span: Span::new(start, end)))
        } else if self.eat_kw("drop") {
            let target = self.parse_lvalue()?;
            Ok(mk!(U::Drop, span: Span::new(start, target.span.end), target))
        } else if self.eat_kw("rename") {
            let target = self.parse_lvalue()?;
            self.need(TokKind::Arrow)?;
            let (new_key, sp) = self.exp_key()?;
            Ok(mk!(U::Rename, target, new_key, span: Span::new(start, sp.end)))
        } else if self.eat_kw("insert") {
            let (key, value) = if matches!(self.peek().kind, TokKind::Ident(_) | TokKind::Str(_))
                && self.peek_at(1).kind == TokKind::Eq
            {
                let k = self.exp_key()?.0;
                self.advance();
                (Some(k), self.parse_expr()?)
            } else {
                (None, self.parse_expr()?)
            };
            let (pos, anchor) = (self.parse_rel_pos()?, self.parse_lvalue()?);
            let span = Span::new(start, anchor.span.end);
            Ok(mk!(U::Insert, span, key, value, pos, anchor))
        } else if self.eat_kw("move") {
            let (target, pos, anchor) = (
                self.parse_lvalue()?,
                self.parse_rel_pos()?,
                self.parse_lvalue()?,
            );
            let span = Span::new(start, anchor.span.end);
            Ok(mk!(U::Move, span, target, pos, anchor))
        } else if matches!(self.kw(), Some("append" | "prepend" | "merge")) {
            let b = self.kw().unwrap().as_bytes()[0];
            self.advance();
            let (target, value, end) = self.lvalue_eq_expr()?;
            let span = Span::new(start, end);
            Ok(match b {
                b'a' => mk!(U::Append, target, value, span),
                b'p' => mk!(U::Prepend, target, value, span),
                _ => mk!(U::Merge, target, value, span),
            })
        } else if self.at_kw("yield") {
            Err(self.err("'yield' is not permitted inside update blocks"))
        } else {
            Err(self.err("expected update verb"))
        }
    }

    fn parse_lvalue(&mut self) -> Result<LValue, SqError> {
        use LValueStep as S;
        use TokKind as T;
        let (root, rspan) = match &self.peek().kind {
            T::Ident(s) if s == "input" || !is_hard_keyword(s) => (s.clone(), self.advance().span),
            _ => return Err(self.err("expected lvalue root identifier")),
        };
        let mut steps = Vec::new();
        loop {
            match self.peek().kind {
                T::Dot => {
                    self.advance();
                    self.req_adj(".")?;
                    steps.push(S::Field(self.exp_ident(true)?.0));
                }
                T::DotAt | T::DotAmp => {
                    let is_attr = self.advance().kind == T::DotAmp;
                    self.req_adj(if is_attr { ".&" } else { ".@" })?;
                    let name = self.exp_key()?.0;
                    steps.push(if is_attr {
                        S::Attr(name)
                    } else {
                        S::Fact(name)
                    });
                }
                T::LBracket if !self.peek().newline_before => {
                    self.advance();
                    let idx = self.parse_expr()?;
                    self.need(T::RBracket)?;
                    steps.push(S::Index(idx));
                }
                _ => break,
            }
        }
        Ok(mk!(LValue, root, steps, span: self.sp(rspan.start)))
    }

    fn parse_check_item(&mut self) -> Result<CheckItem, SqError> {
        use CheckItem as C;
        let start = self.peek().span.start;
        if self.eat_kw("let") {
            let (pat, ty, value, end) = self.let_parts()?;
            Ok(mk!(C::Let, pat; ty; value; span: Span::new(start, end)))
        } else if self.eat_kw("where") {
            let cond = self.parse_expr()?;
            Ok(mk!(C::Where, span: Span::new(start, cond.span.end); cond))
        } else if matches!(self.kw(), Some("assert" | "warn")) {
            let is_warn = self.advance().kind == TokKind::Ident(String::from("warn"));
            let on_view = if self.eat_kw("on") {
                let v = self.parse_expr()?;
                self.need(TokKind::Colon)?;
                Some(v)
            } else {
                None
            };
            let (cond, message) = (self.parse_expr()?, self.opt_kw_expr("else")?);
            Ok(mk!(C::Rule, is_warn; on_view; cond; message; span: self.sp(start)))
        } else if self.eat_kw("for") {
            let (pat, source, header_where) = self.for_header()?;
            let items = self.parse_stmt_block(false, Self::parse_check_item)?;
            Ok(mk!(C::For, pat; source; header_where; items; span: self.sp(start)))
        } else {
            Err(self.err("expected 'assert', 'warn', 'let', 'where', or 'for'"))
        }
    }
}
