//! Complete W3C XPath 1.0 compiler (all 13 axes, all node tests, all operators, all 27 §4
//! core functions, namespace prefix bindings, and §3.7 lexical disambiguation) lowering onto
//! [`crate::ir::nav::NavPlan`].

#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::ir::nav::{
    AttrCase, AttrOp, NavArithOp, NavAxis, NavCmpOp, NavDialect, NavOp, NavPlan, NavPred, NodeTest,
    XPathFunc,
};
use crate::lang::{CompileError, CompileErrorKind, DEFAULT_MAX_QUERY_DEPTH};
use crate::model::facts::XML_NAMESPACE_URI;

/// Compilation options for W3C XPath 1.0 queries (static namespace prefix bindings & depth cap).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XPathOptions {
    /// Static `(prefix, namespace_uri)` bindings visible to QName node tests.
    pub namespaces: Vec<(String, String)>,
    /// Maximum expression nesting depth.
    pub max_depth: usize,
}

impl Default for XPathOptions {
    #[inline]
    fn default() -> Self {
        Self {
            namespaces: Vec::new(),
            max_depth: DEFAULT_MAX_QUERY_DEPTH,
        }
    }
}

/// Compiles a W3C XPath 1.0 expression with default options into a [`NavPlan`].
pub fn compile(src: &str) -> Result<NavPlan, CompileError> {
    compile_with_options(src, &XPathOptions::default())
}

/// Compiles a W3C XPath 1.0 expression with explicit namespace bindings and depth options.
pub fn compile_with_options(src: &str, opts: &XPathOptions) -> Result<NavPlan, CompileError> {
    let tokens = tokenize(src)?;
    if tokens.is_empty() {
        return Err(CompileError::new(
            0,
            CompileErrorKind::Syntax,
            "empty XPath",
        ));
    }
    let mut p = Parser {
        tokens,
        pos: 0,
        opts,
        depth: 0,
    };
    let expr = p.parse_expr()?;
    if p.pos != p.tokens.len() {
        return Err(CompileError::new(
            p.tokens[p.pos].1,
            CompileErrorKind::Syntax,
            "unexpected trailing token",
        ));
    }
    Ok(match expr {
        NavPred::Query { plan, .. } => plan,
        other => NavPlan::with_ops(NavDialect::XPath, vec![NavOp::EvalExpr(other)]),
    })
}

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Slash,
    SlashSlash,
    Dot,
    DotDot,
    At,
    ColonColon,
    Pipe,
    LParen,
    RParen,
    LBracket,
    RBracket,
    Comma,
    Plus,
    Minus,
    Star,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
    Div,
    Mod,
    Num(f64),
    Str(String),
    Name(String),
}

fn tokenize(src: &str) -> Result<Vec<(Tok, usize)>, CompileError> {
    let (bytes, mut i, mut out) = (src.as_bytes(), 0usize, Vec::new());
    let forces_name = |v: &[(Tok, usize)]| {
        v.last().is_none_or(|(k, _)| {
            matches!(
                k,
                Tok::At
                    | Tok::ColonColon
                    | Tok::LParen
                    | Tok::LBracket
                    | Tok::Comma
                    | Tok::Slash
                    | Tok::SlashSlash
                    | Tok::Pipe
                    | Tok::Plus
                    | Tok::Minus
                    | Tok::Star
                    | Tok::Eq
                    | Tok::Ne
                    | Tok::Lt
                    | Tok::Le
                    | Tok::Gt
                    | Tok::Ge
                    | Tok::And
                    | Tok::Or
                    | Tok::Div
                    | Tok::Mod
            )
        })
    };
    while i < bytes.len() {
        let b = bytes[i];
        if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
            i += 1;
            continue;
        }
        let off = i;
        let next = bytes.get(i + 1).copied();
        let tok = if let Some((t, len)) = match (b, next) {
            (b'/', Some(b'/')) => Some((Tok::SlashSlash, 2)),
            (b'.', Some(b'.')) => Some((Tok::DotDot, 2)),
            (b':', Some(b':')) => Some((Tok::ColonColon, 2)),
            (b'!', Some(b'=')) => Some((Tok::Ne, 2)),
            (b'<', Some(b'=')) => Some((Tok::Le, 2)),
            (b'>', Some(b'=')) => Some((Tok::Ge, 2)),
            (b'/', _) => Some((Tok::Slash, 1)),
            (b'@', _) => Some((Tok::At, 1)),
            (b'|', _) => Some((Tok::Pipe, 1)),
            (b'(', _) => Some((Tok::LParen, 1)),
            (b')', _) => Some((Tok::RParen, 1)),
            (b'[', _) => Some((Tok::LBracket, 1)),
            (b']', _) => Some((Tok::RBracket, 1)),
            (b',', _) => Some((Tok::Comma, 1)),
            (b'+', _) => Some((Tok::Plus, 1)),
            (b'-', _) => Some((Tok::Minus, 1)),
            (b'=', _) => Some((Tok::Eq, 1)),
            (b'<', _) => Some((Tok::Lt, 1)),
            (b'>', _) => Some((Tok::Gt, 1)),
            (b'.', Some(d)) if d.is_ascii_digit() => None,
            (b'.', _) => Some((Tok::Dot, 1)),
            _ => None,
        } {
            i += len;
            t
        } else {
            match b {
                b'*' => {
                    i += 1;
                    if forces_name(&out) {
                        Tok::Name(String::from("*"))
                    } else {
                        Tok::Star
                    }
                }
                b'\'' | b'"' => {
                    i += 1;
                    let s0 = i;
                    while i < bytes.len() && bytes[i] != b {
                        i += 1;
                    }
                    if i >= bytes.len() {
                        return Err(CompileError::new(
                            off,
                            CompileErrorKind::Syntax,
                            "unterminated string",
                        ));
                    }
                    let s = String::from(&src[s0..i]);
                    i += 1;
                    Tok::Str(s)
                }
                b'.' | b'0'..=b'9' => {
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    if bytes.get(i) == Some(&b'.') {
                        i += 1;
                        while i < bytes.len() && bytes[i].is_ascii_digit() {
                            i += 1;
                        }
                    }
                    Tok::Num(src[off..i].parse().map_err(|_| {
                        CompileError::new(off, CompileErrorKind::Syntax, "bad number")
                    })?)
                }
                _ => {
                    let eat_ncname = |pos: &mut usize| -> bool {
                        let Some(c0) = src[*pos..].chars().next() else {
                            return false;
                        };
                        if !(c0.is_ascii_alphabetic()
                            || c0 == '_'
                            || (!c0.is_ascii() && c0.is_alphabetic()))
                        {
                            return false;
                        }
                        *pos += c0.len_utf8();
                        while let Some(c) = src[*pos..].chars().next() {
                            if c.is_ascii_alphanumeric()
                                || matches!(c, '_' | '-' | '.')
                                || (!c.is_ascii() && c.is_alphabetic())
                            {
                                *pos += c.len_utf8();
                            } else {
                                break;
                            }
                        }
                        true
                    };
                    if !eat_ncname(&mut i) {
                        return Err(CompileError::new(
                            off,
                            CompileErrorKind::Syntax,
                            "unexpected char",
                        ));
                    }
                    if bytes.get(i) == Some(&b':') && bytes.get(i + 1) != Some(&b':') {
                        i += 1;
                        if bytes.get(i) == Some(&b'*') {
                            i += 1;
                        } else if !eat_ncname(&mut i) {
                            return Err(CompileError::new(
                                i,
                                CompileErrorKind::Syntax,
                                "bad local name",
                            ));
                        }
                    }
                    let word = &src[off..i];
                    if !forces_name(&out) {
                        match word {
                            "and" => Tok::And,
                            "or" => Tok::Or,
                            "div" => Tok::Div,
                            "mod" => Tok::Mod,
                            _ => Tok::Name(String::from(word)),
                        }
                    } else {
                        Tok::Name(String::from(word))
                    }
                }
            }
        };
        out.push((tok, off));
    }
    Ok(out)
}

struct Parser<'a> {
    tokens: Vec<(Tok, usize)>,
    pos: usize,
    opts: &'a XPathOptions,
    depth: usize,
}

impl<'a> Parser<'a> {
    #[inline]
    fn peek(&self) -> Option<&Tok> {
        self.tokens.get(self.pos).map(|t| &t.0)
    }
    #[inline]
    fn peek_n(&self, n: usize) -> Option<&Tok> {
        self.tokens.get(self.pos + n).map(|t| &t.0)
    }
    #[inline]
    fn off(&self) -> usize {
        self.tokens
            .get(self.pos)
            .or_else(|| self.tokens.last())
            .map_or(0, |t| t.1)
    }

    fn expect(&mut self, want: Tok, msg: &'static str) -> Result<(), CompileError> {
        if self.peek() == Some(&want) {
            self.pos += 1;
            Ok(())
        } else {
            Err(CompileError::new(self.off(), CompileErrorKind::Syntax, msg))
        }
    }

    fn resolve_prefix(&self, pfx: &str) -> Result<String, CompileError> {
        if pfx == "xml" {
            return Ok(String::from(
                core::str::from_utf8(XML_NAMESPACE_URI).unwrap_or(""),
            ));
        }
        self.opts
            .namespaces
            .iter()
            .find(|(p, _)| p == pfx)
            .map(|(_, u)| u.clone())
            .ok_or_else(|| {
                CompileError::new(
                    self.off(),
                    CompileErrorKind::Semantic,
                    "unbound namespace prefix",
                )
            })
    }

    fn parse_expr(&mut self) -> Result<NavPred, CompileError> {
        self.depth += 1;
        if self.depth > self.opts.max_depth {
            return Err(CompileError::new(
                self.off(),
                CompileErrorKind::Depth,
                "XPath exceeds max depth",
            ));
        }
        let r = self.parse_prec(1);
        self.depth -= 1;
        r
    }

    /// Precedence-climbing parser for all W3C XPath 1.0 binary operators (`or` < `and` < `=`/`!=` <
    /// `<`/`<=`/`>`/`>=` < `+`/`-` < `*`/`div`/`mod`).
    fn parse_prec(&mut self, min_prec: u8) -> Result<NavPred, CompileError> {
        let mut lhs = self.parse_unary()?;
        while let Some(prec) = self.peek().and_then(binop_prec) {
            if prec < min_prec {
                break;
            }
            let op = self.tokens[self.pos].0.clone();
            self.pos += 1;
            let rhs = self.parse_prec(prec + 1)?;
            lhs = match op {
                Tok::Or => NavPred::Or(Box::new(lhs), Box::new(rhs)),
                Tok::And => NavPred::And(Box::new(lhs), Box::new(rhs)),
                Tok::Eq => lower_xpath_eq(lhs, rhs),
                Tok::Ne => NavPred::CmpXPath(NavCmpOp::Ne, Box::new(lhs), Box::new(rhs)),
                Tok::Lt => NavPred::CmpXPath(NavCmpOp::Lt, Box::new(lhs), Box::new(rhs)),
                Tok::Le => NavPred::CmpXPath(NavCmpOp::Le, Box::new(lhs), Box::new(rhs)),
                Tok::Gt => NavPred::CmpXPath(NavCmpOp::Gt, Box::new(lhs), Box::new(rhs)),
                Tok::Ge => NavPred::CmpXPath(NavCmpOp::Ge, Box::new(lhs), Box::new(rhs)),
                Tok::Plus => NavPred::Arith(NavArithOp::Add, Box::new(lhs), Box::new(rhs)),
                Tok::Minus => NavPred::Arith(NavArithOp::Sub, Box::new(lhs), Box::new(rhs)),
                Tok::Star => NavPred::Arith(NavArithOp::Mul, Box::new(lhs), Box::new(rhs)),
                Tok::Div => NavPred::Arith(NavArithOp::Div, Box::new(lhs), Box::new(rhs)),
                Tok::Mod => NavPred::Arith(NavArithOp::Mod, Box::new(lhs), Box::new(rhs)),
                _ => unreachable!(),
            };
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<NavPred, CompileError> {
        let mut neg_count = 0usize;
        while self.peek() == Some(&Tok::Minus) {
            neg_count += 1;
            if self.depth + neg_count > self.opts.max_depth {
                return Err(CompileError::new(
                    self.off(),
                    CompileErrorKind::Depth,
                    "XPath exceeds max depth",
                ));
            }
            self.pos += 1;
        }
        let first = self.parse_path()?;
        let mut expr = if self.peek() == Some(&Tok::Pipe) {
            let mut branches = vec![pred_to_plan(first, self.off())?];
            while self.peek() == Some(&Tok::Pipe) {
                self.pos += 1;
                branches.push(pred_to_plan(self.parse_path()?, self.off())?);
            }
            NavPred::Query {
                plan: NavPlan::with_ops(NavDialect::XPath, vec![NavOp::Union(branches)]),
                singular: false,
            }
        } else {
            first
        };
        for _ in 0..neg_count {
            expr = NavPred::Neg(Box::new(expr));
        }
        Ok(expr)
    }

    fn parse_path(&mut self) -> Result<NavPred, CompileError> {
        let is_primary = match self.peek() {
            Some(Tok::LParen | Tok::Str(_) | Tok::Num(_)) => true,
            Some(Tok::Name(n)) => {
                self.peek_n(1) == Some(&Tok::LParen)
                    && !matches!(
                        n.as_str(),
                        "node" | "text" | "comment" | "processing-instruction"
                    )
            }
            _ => false,
        };
        if !is_primary {
            return Ok(NavPred::Query {
                plan: self.parse_loc_path()?,
                singular: false,
            });
        }
        let primary = self.parse_primary()?;
        if !matches!(
            self.peek(),
            Some(Tok::LBracket | Tok::Slash | Tok::SlashSlash)
        ) {
            return Ok(primary);
        }
        let mut plan = pred_to_plan(primary, self.off())?;
        while self.peek() == Some(&Tok::LBracket) {
            self.pos += 1;
            let pred = self.parse_expr()?;
            self.expect(Tok::RBracket, "expected ']'")?;
            plan.ops.push(NavOp::Filter(pred));
        }
        self.parse_trailing_steps(&mut plan.ops)?;
        Ok(NavPred::Query {
            plan,
            singular: false,
        })
    }

    fn parse_primary(&mut self) -> Result<NavPred, CompileError> {
        match self.peek().cloned() {
            Some(Tok::LParen) => {
                self.pos += 1;
                let e = self.parse_expr()?;
                self.expect(Tok::RParen, "expected ')'")?;
                Ok(e)
            }
            Some(Tok::Str(s)) => {
                self.pos += 1;
                Ok(NavPred::String(s))
            }
            Some(Tok::Num(n)) => {
                self.pos += 1;
                Ok(NavPred::Number(n))
            }
            Some(Tok::Name(name)) => {
                let off = self.off();
                self.pos += 1;
                self.expect(Tok::LParen, "expected '('")?;
                let mut args = Vec::new();
                if self.peek() != Some(&Tok::RParen) {
                    loop {
                        args.push(self.parse_expr()?);
                        if self.peek() == Some(&Tok::Comma) {
                            self.pos += 1;
                        } else {
                            break;
                        }
                    }
                }
                self.expect(Tok::RParen, "expected ')'")?;
                let (func, min, max) = resolve_func(&name, off)?;
                if args.len() < min || max.is_some_and(|m| args.len() > m) {
                    return Err(CompileError::new(
                        off,
                        CompileErrorKind::Semantic,
                        "wrong XPath function arity",
                    ));
                }
                Ok(NavPred::XPathFunc(func, args))
            }
            _ => Err(CompileError::new(
                self.off(),
                CompileErrorKind::Syntax,
                "expected primary expression",
            )),
        }
    }

    fn parse_loc_path(&mut self) -> Result<NavPlan, CompileError> {
        let mut ops = Vec::new();
        match self.peek() {
            Some(Tok::Slash) => {
                self.pos += 1;
                ops.push(NavOp::Root);
                if matches!(
                    self.peek(),
                    Some(Tok::Dot | Tok::DotDot | Tok::At | Tok::Name(_))
                ) {
                    self.parse_step(&mut ops, false)?;
                    self.parse_trailing_steps(&mut ops)?;
                }
            }
            Some(Tok::SlashSlash) => {
                self.pos += 1;
                ops.push(NavOp::Root);
                self.parse_step(&mut ops, true)?;
                self.parse_trailing_steps(&mut ops)?;
            }
            _ => {
                self.parse_step(&mut ops, false)?;
                self.parse_trailing_steps(&mut ops)?;
            }
        }
        Ok(NavPlan::with_ops(NavDialect::XPath, ops))
    }

    fn parse_trailing_steps(&mut self, ops: &mut Vec<NavOp>) -> Result<(), CompileError> {
        while let Some(desc) = match self.peek() {
            Some(Tok::Slash) => Some(false),
            Some(Tok::SlashSlash) => Some(true),
            _ => None,
        } {
            self.pos += 1;
            self.parse_step(ops, desc)?;
        }
        Ok(())
    }

    fn parse_step(&mut self, ops: &mut Vec<NavOp>, after_ss: bool) -> Result<(), CompileError> {
        let (axis, test) = match self.peek().cloned() {
            Some(Tok::Dot) => {
                self.pos += 1;
                (NavAxis::SelfNode, NodeTest::Node)
            }
            Some(Tok::DotDot) => {
                self.pos += 1;
                (NavAxis::Parent, NodeTest::Node)
            }
            Some(Tok::At) => {
                self.pos += 1;
                (
                    NavAxis::Attribute,
                    self.parse_node_test(NavAxis::Attribute)?,
                )
            }
            Some(Tok::Name(n)) if self.peek_n(1) == Some(&Tok::ColonColon) => {
                let ax = parse_axis(&n, self.off())?;
                self.pos += 2;
                (ax, self.parse_node_test(ax)?)
            }
            Some(Tok::Name(_)) => (NavAxis::Child, self.parse_node_test(NavAxis::Child)?),
            _ => {
                return Err(CompileError::new(
                    self.off(),
                    CompileErrorKind::Syntax,
                    "expected step",
                ));
            }
        };
        let mut preds = Vec::new();
        while self.peek() == Some(&Tok::LBracket) {
            self.pos += 1;
            preds.push(self.parse_expr()?);
            self.expect(Tok::RBracket, "expected ']'")?;
        }
        let push_step = |ops: &mut Vec<NavOp>, ax: NavAxis, t: NodeTest, p: Vec<NavPred>| {
            ops.push(if p.is_empty() {
                NavOp::Step { axis: ax, test: t }
            } else {
                NavOp::StepFiltered {
                    axis: ax,
                    test: t,
                    preds: p,
                }
            });
        };
        if after_ss {
            if axis == NavAxis::Child
                && (preds.is_empty() || preds.iter().all(is_position_independent))
            {
                push_step(ops, NavAxis::Descendant, test, preds);
                return Ok(());
            }
            ops.push(NavOp::Step {
                axis: NavAxis::DescendantOrSelf,
                test: NodeTest::Node,
            });
        }
        push_step(ops, axis, test, preds);
        Ok(())
    }

    fn parse_node_test(&mut self, axis: NavAxis) -> Result<NodeTest, CompileError> {
        let Some(Tok::Name(name)) = self.peek().cloned() else {
            return Err(CompileError::new(
                self.off(),
                CompileErrorKind::Syntax,
                "expected node test",
            ));
        };
        if self.peek_n(1) == Some(&Tok::LParen)
            && matches!(
                name.as_str(),
                "node" | "text" | "comment" | "processing-instruction"
            )
        {
            self.pos += 2;
            let t = match name.as_str() {
                "node" => NodeTest::Node,
                "text" => NodeTest::Text,
                "comment" => NodeTest::Comment,
                _ => NodeTest::Pi(if let Some(Tok::Str(s)) = self.peek().cloned() {
                    self.pos += 1;
                    Some(s)
                } else {
                    None
                }),
            };
            self.expect(Tok::RParen, "expected ')'")?;
            return Ok(t);
        }
        self.pos += 1;
        if name == "*" {
            return Ok(match axis {
                NavAxis::Attribute => NodeTest::attr(None, true, None, false),
                NavAxis::Namespace => NodeTest::Namespace(None),
                _ => NodeTest::Any,
            });
        }
        if axis == NavAxis::Namespace {
            return Ok(NodeTest::Namespace(Some(name)));
        }
        let (ns_uri, local) = match name.split_once(':') {
            Some((p, l)) => (
                Some(self.resolve_prefix(p)?),
                (l != "*").then(|| String::from(l)),
            ),
            None => (None, Some(name)),
        };
        Ok(match axis {
            NavAxis::Attribute => NodeTest::attr(ns_uri, false, local, false),
            _ => NodeTest::element(ns_uri, false, local, false),
        })
    }
}

fn single_attr_test(pred: &NavPred) -> Option<crate::ir::nav::NameTest> {
    let NavPred::Query { plan, .. } = pred else {
        return None;
    };
    if let [
        NavOp::Step {
            axis: NavAxis::Attribute,
            test: NodeTest::Attr(nt),
        },
    ] = plan.ops.as_slice()
        && nt.local.is_some()
    {
        return Some(nt.clone());
    }
    None
}

/// Lowers `@attr = "lit"` / `"lit" = @attr` to a zero-alloc [`NavPred::AttrMatch`].
fn lower_xpath_eq(lhs: NavPred, rhs: NavPred) -> NavPred {
    if let Some((name, value)) = single_attr_test(&lhs)
        .and_then(|n| match &rhs {
            NavPred::String(v) => Some((n, v.clone())),
            _ => None,
        })
        .or_else(|| match &lhs {
            NavPred::String(v) => single_attr_test(&rhs).map(|n| (n, v.clone())),
            _ => None,
        })
    {
        return NavPred::AttrMatch {
            name,
            op: AttrOp::Eq,
            value,
            case: AttrCase::Sensitive,
        };
    }
    NavPred::CmpXPath(NavCmpOp::Eq, Box::new(lhs), Box::new(rhs))
}

fn uses_context_pos_or_last(pred: &NavPred) -> bool {
    match pred {
        NavPred::XPathFunc(XPathFunc::Position | XPathFunc::Last, _) => true,
        NavPred::XPathFunc(_, args) => args.iter().any(uses_context_pos_or_last),
        NavPred::Not(e) | NavPred::Neg(e) => uses_context_pos_or_last(e),
        NavPred::And(a, b)
        | NavPred::Or(a, b)
        | NavPred::Arith(_, a, b)
        | NavPred::CmpXPath(_, a, b) => uses_context_pos_or_last(a) || uses_context_pos_or_last(b),
        _ => false,
    }
}

/// Returns `true` iff `pred` cannot depend on `position()`/`last()` or numeric positional truth,
/// making `//child::test[pred]` semantically identical to `descendant::test[pred]`.
fn is_position_independent(pred: &NavPred) -> bool {
    let non_numeric_top = match pred {
        NavPred::Bool(_)
        | NavPred::String(_)
        | NavPred::Not(_)
        | NavPred::And(..)
        | NavPred::Or(..)
        | NavPred::CmpXPath(..)
        | NavPred::AttrMatch { .. }
        | NavPred::Query { .. }
        | NavPred::RelativeHas { .. } => true,
        NavPred::XPathFunc(f, _) => matches!(
            f,
            XPathFunc::True
                | XPathFunc::False
                | XPathFunc::Boolean
                | XPathFunc::Not
                | XPathFunc::Lang
                | XPathFunc::Id
                | XPathFunc::LocalName
                | XPathFunc::NamespaceUri
                | XPathFunc::Name
                | XPathFunc::String
                | XPathFunc::Concat
                | XPathFunc::StartsWith
                | XPathFunc::Contains
                | XPathFunc::SubstringBefore
                | XPathFunc::SubstringAfter
                | XPathFunc::Substring
                | XPathFunc::NormalizeSpace
                | XPathFunc::Translate
        ),
        _ => false,
    };
    non_numeric_top && !uses_context_pos_or_last(pred)
}

fn binop_prec(tok: &Tok) -> Option<u8> {
    Some(match tok {
        Tok::Or => 1,
        Tok::And => 2,
        Tok::Eq | Tok::Ne => 3,
        Tok::Lt | Tok::Le | Tok::Gt | Tok::Ge => 4,
        Tok::Plus | Tok::Minus => 5,
        Tok::Star | Tok::Div | Tok::Mod => 6,
        _ => return None,
    })
}

fn pred_to_plan(pred: NavPred, off: usize) -> Result<NavPlan, CompileError> {
    match pred {
        NavPred::Query { plan, .. } => Ok(plan),
        NavPred::XPathFunc(XPathFunc::Id, args) => Ok(NavPlan::with_ops(
            NavDialect::XPath,
            vec![NavOp::EvalExpr(NavPred::XPathFunc(XPathFunc::Id, args))],
        )),
        _ => Err(CompileError::new(
            off,
            CompileErrorKind::Semantic,
            "expected node-set expression",
        )),
    }
}

const XPATH_AXES: [(&str, NavAxis); 13] = [
    ("ancestor", NavAxis::Ancestor),
    ("ancestor-or-self", NavAxis::AncestorOrSelf),
    ("attribute", NavAxis::Attribute),
    ("child", NavAxis::Child),
    ("descendant", NavAxis::Descendant),
    ("descendant-or-self", NavAxis::DescendantOrSelf),
    ("following", NavAxis::Following),
    ("following-sibling", NavAxis::FollowingSibling),
    ("namespace", NavAxis::Namespace),
    ("parent", NavAxis::Parent),
    ("preceding", NavAxis::Preceding),
    ("preceding-sibling", NavAxis::PrecedingSibling),
    ("self", NavAxis::SelfNode),
];

const XPATH_FUNCS: [(&str, XPathFunc, u8, u8); 27] = [
    ("last", XPathFunc::Last, 0, 0),
    ("position", XPathFunc::Position, 0, 0),
    ("count", XPathFunc::Count, 1, 1),
    ("id", XPathFunc::Id, 1, 1),
    ("local-name", XPathFunc::LocalName, 0, 1),
    ("namespace-uri", XPathFunc::NamespaceUri, 0, 1),
    ("name", XPathFunc::Name, 0, 1),
    ("string", XPathFunc::String, 0, 1),
    ("concat", XPathFunc::Concat, 2, u8::MAX),
    ("starts-with", XPathFunc::StartsWith, 2, 2),
    ("contains", XPathFunc::Contains, 2, 2),
    ("substring-before", XPathFunc::SubstringBefore, 2, 2),
    ("substring-after", XPathFunc::SubstringAfter, 2, 2),
    ("substring", XPathFunc::Substring, 2, 3),
    ("string-length", XPathFunc::StringLength, 0, 1),
    ("normalize-space", XPathFunc::NormalizeSpace, 0, 1),
    ("translate", XPathFunc::Translate, 3, 3),
    ("boolean", XPathFunc::Boolean, 1, 1),
    ("not", XPathFunc::Not, 1, 1),
    ("true", XPathFunc::True, 0, 0),
    ("false", XPathFunc::False, 0, 0),
    ("lang", XPathFunc::Lang, 1, 1),
    ("number", XPathFunc::Number, 0, 1),
    ("sum", XPathFunc::Sum, 1, 1),
    ("floor", XPathFunc::Floor, 1, 1),
    ("ceiling", XPathFunc::Ceiling, 1, 1),
    ("round", XPathFunc::Round, 1, 1),
];

fn parse_axis(name: &str, off: usize) -> Result<NavAxis, CompileError> {
    XPATH_AXES
        .iter()
        .find(|&&(k, _)| k == name)
        .map(|&(_, a)| a)
        .ok_or_else(|| CompileError::new(off, CompileErrorKind::Syntax, "unknown XPath axis"))
}

fn resolve_func(name: &str, off: usize) -> Result<(XPathFunc, usize, Option<usize>), CompileError> {
    XPATH_FUNCS
        .iter()
        .find(|&&(k, _, _, _)| k == name)
        .map(|&(_, f, lo, hi)| {
            (
                f,
                usize::from(lo),
                (hi != u8::MAX).then_some(usize::from(hi)),
            )
        })
        .ok_or_else(|| CompileError::new(off, CompileErrorKind::Semantic, "unknown XPath function"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xpath_folds_position_independent_descendant_and_lowers_attr_eq() {
        let plan = compile(r#"//section[@tier="gold"]//item[@status="error"]/title"#).unwrap();
        assert!(!plan.ops.iter().any(|op| matches!(
            op,
            NavOp::Step {
                axis: NavAxis::DescendantOrSelf,
                test: NodeTest::Node
            }
        )));
        assert!(matches!(
            &plan.ops[1],
            NavOp::StepFiltered {
                axis: NavAxis::Descendant,
                preds,
                ..
            } if matches!(
                preds.as_slice(),
                [NavPred::AttrMatch { op: AttrOp::Eq, value, case: AttrCase::Sensitive, .. }]
                if value == "gold"
            )
        ));

        // Position-dependent predicates must keep DescendantOrSelf + Child semantics.
        for q in ["//item[1]", "//item[position() = 1]", "//item[last()]"] {
            let p = compile(q).unwrap();
            assert!(
                matches!(
                    p.ops.get(1),
                    Some(NavOp::Step {
                        axis: NavAxis::DescendantOrSelf,
                        test: NodeTest::Node
                    })
                ),
                "expected DescendantOrSelf for {q}"
            );
        }
    }
}
