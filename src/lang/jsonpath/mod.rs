//! Strict RFC 9535 JSONPath compiler (including Errata 8343 & 8352, singular-query rules,
//! negative slices, §2.4 function type checking, and §2.7 normalized paths) lowering onto
//! [`crate::ir::nav::NavPlan`].

#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::ir::nav::{
    JsonPathFunc, NavAxis, NavCmpOp, NavDialect, NavOp, NavPlan, NavPred, NodeTest,
};
use crate::lang::{CompileError, CompileErrorKind, DEFAULT_MAX_QUERY_DEPTH, hex_nib, is_ascii_ws};

const MAX_SAFE_INT: i64 = (1i64 << 53) - 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExprType {
    Value,
    Logical,
    Nodes,
}

/// Compiles an RFC 9535 JSONPath query string into a [`NavPlan`].
pub fn compile(src: &str) -> Result<NavPlan, CompileError> {
    compile_inner(src, false)
}

/// Compiles an RFC 9535 JSONPath query string with §2.7 normalized path tracking enabled.
pub fn compile_with_paths(src: &str) -> Result<NavPlan, CompileError> {
    compile_inner(src, true)
}

fn compile_inner(src: &str, track_paths: bool) -> Result<NavPlan, CompileError> {
    let mut p = Parser {
        src,
        bytes: src.as_bytes(),
        pos: 0,
        depth: 0,
    };
    if p.peek() != Some(b'$') {
        return Err(p.syn("JSONPath query must start with '$'"));
    }
    p.pos += 1;
    let (mut plan, _) = p.parse_query(true)?;
    if p.pos != p.bytes.len() {
        return Err(p.syn("unexpected trailing characters"));
    }
    plan.track_normalized_paths = track_paths;
    Ok(plan)
}

struct Parser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> Parser<'a> {
    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }
    #[inline]
    fn syn(&self, m: &'static str) -> CompileError {
        CompileError::new(self.pos, CompileErrorKind::Syntax, m)
    }
    #[inline]
    fn sem(&self, m: &'static str) -> CompileError {
        CompileError::new(self.pos, CompileErrorKind::Semantic, m)
    }

    #[inline]
    fn skip_s(&mut self) -> bool {
        let start = self.pos;
        while self.peek().is_some_and(is_ascii_ws) {
            self.pos += 1;
        }
        self.pos > start
    }

    fn enter(&mut self) -> Result<(), CompileError> {
        self.depth += 1;
        if self.depth > DEFAULT_MAX_QUERY_DEPTH {
            Err(CompileError::new(
                self.pos,
                CompileErrorKind::Depth,
                "JSONPath exceeds maximum nesting depth",
            ))
        } else {
            Ok(())
        }
    }

    fn parse_query(&mut self, is_root: bool) -> Result<(NavPlan, bool), CompileError> {
        self.enter()?;
        let (mut ops, mut singular) = (
            if is_root {
                vec![NavOp::Root]
            } else {
                Vec::new()
            },
            true,
        );
        loop {
            let saved = self.pos;
            self.skip_s();
            match self.peek() {
                Some(b'[') => {
                    self.pos += 1;
                    let (op, seg_s) = self.parse_bracket(false)?;
                    singular &= seg_s;
                    ops.push(op);
                }
                Some(b'.') => {
                    let desc = self.bytes.get(self.pos + 1) == Some(&b'.');
                    self.pos += if desc { 2 } else { 1 };
                    if desc {
                        singular = false;
                    }
                    match self.peek() {
                        Some(b'[') if desc => {
                            self.pos += 1;
                            ops.push(self.parse_bracket(true)?.0);
                        }
                        Some(b'*') => {
                            self.pos += 1;
                            singular = false;
                            let s = NavOp::Step {
                                axis: NavAxis::Child,
                                test: NodeTest::Any,
                            };
                            ops.push(if desc {
                                NavOp::DescendantApply(vec![NavPlan::with_ops(
                                    NavDialect::JsonPath,
                                    vec![s],
                                )])
                            } else {
                                s
                            });
                        }
                        Some(_) => {
                            let s = NavOp::Step {
                                axis: NavAxis::Child,
                                test: NodeTest::key(self.parse_shorthand()?),
                            };
                            ops.push(if desc {
                                NavOp::DescendantApply(vec![NavPlan::with_ops(
                                    NavDialect::JsonPath,
                                    vec![s],
                                )])
                            } else {
                                s
                            });
                        }
                        None => {
                            self.depth -= 1;
                            return Err(self.syn("unexpected end of query after '.'"));
                        }
                    }
                }
                _ => {
                    self.pos = saved;
                    break;
                }
            }
        }
        self.depth -= 1;
        Ok((NavPlan::with_ops(NavDialect::JsonPath, ops), singular))
    }

    fn parse_bracket(&mut self, is_desc: bool) -> Result<(NavOp, bool), CompileError> {
        let mut has_ws = self.skip_s();
        if self.peek() == Some(b']') {
            return Err(self.syn("empty '[]' is not allowed"));
        }
        let (mut branches, mut first_ni) = (Vec::new(), false);
        loop {
            let (op, ni) = match self.peek() {
                Some(b'\'' | b'"') => (
                    NavOp::Step {
                        axis: NavAxis::Child,
                        test: NodeTest::key(self.parse_str()?),
                    },
                    true,
                ),
                Some(b'*') => {
                    self.pos += 1;
                    (
                        NavOp::Step {
                            axis: NavAxis::Child,
                            test: NodeTest::Any,
                        },
                        false,
                    )
                }
                Some(b'?') => {
                    self.pos += 1;
                    self.skip_s();
                    let (pred, ty) = self.parse_or(false)?;
                    if ty == ExprType::Value {
                        return Err(self.sem("ValueType cannot be filter test"));
                    }
                    (NavOp::JsonFilterChildren(pred), false)
                }
                Some(b':' | b'-' | b'0'..=b'9') => {
                    let (test, is_idx) = self.parse_index_or_slice()?;
                    (
                        NavOp::Step {
                            axis: NavAxis::Child,
                            test,
                        },
                        is_idx,
                    )
                }
                _ => return Err(self.syn("expected selector inside '['")),
            };
            if branches.is_empty() {
                first_ni = ni;
            }
            branches.push(op);
            has_ws |= self.skip_s();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    has_ws |= self.skip_s();
                    if self.peek() == Some(b']') {
                        return Err(self.syn("trailing comma before ']'"));
                    }
                }
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(self.syn("expected ',' or ']'")),
            }
        }
        let singular = !is_desc && branches.len() == 1 && first_ni && !has_ws;
        let wrap = |v: Vec<NavOp>| {
            v.into_iter()
                .map(|o| NavPlan::with_ops(NavDialect::JsonPath, vec![o]))
                .collect()
        };
        let op = if is_desc {
            NavOp::DescendantApply(wrap(branches))
        } else if branches.len() == 1 {
            branches.pop().unwrap()
        } else {
            NavOp::Union(wrap(branches))
        };
        Ok((op, singular))
    }

    fn parse_shorthand(&mut self) -> Result<String, CompileError> {
        let start = self.pos;
        let mut chars = self.src[self.pos..].chars();
        let first = chars
            .next()
            .filter(|&c| c.is_ascii_alphabetic() || c == '_' || (c as u32) >= 0x80)
            .ok_or_else(|| self.syn("invalid member-name-shorthand"))?;
        self.pos += first.len_utf8();
        for ch in chars {
            if ch.is_ascii_alphanumeric() || ch == '_' || (ch as u32) >= 0x80 {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
        Ok(String::from(&self.src[start..self.pos]))
    }

    fn parse_index_or_slice(&mut self) -> Result<(NodeTest, bool), CompileError> {
        let start = if self.peek() == Some(b':') {
            None
        } else {
            Some(self.parse_rfc_int()?)
        };
        let saved = self.pos;
        self.skip_s();
        if self.peek() != Some(b':') {
            self.pos = saved;
            return Ok((NodeTest::Index(start.unwrap()), true));
        }
        self.pos += 1;
        self.skip_s();
        let end = if matches!(self.peek(), Some(b'-' | b'0'..=b'9')) {
            Some(self.parse_rfc_int()?)
        } else {
            None
        };
        let saved2 = self.pos;
        self.skip_s();
        let step = if self.peek() == Some(b':') {
            self.pos += 1;
            self.skip_s();
            if matches!(self.peek(), Some(b'-' | b'0'..=b'9')) {
                self.parse_rfc_int()?
            } else {
                1
            }
        } else {
            self.pos = saved2;
            1
        };
        Ok((NodeTest::Slice { start, end, step }, false))
    }

    fn parse_rfc_int(&mut self) -> Result<i64, CompileError> {
        let start = self.pos;
        let neg = self.peek() == Some(b'-');
        if neg {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                if neg {
                    return Err(CompileError::new(
                        start,
                        CompileErrorKind::Syntax,
                        "'-0' not allowed",
                    ));
                }
                self.pos += 1;
                if self.peek().is_some_and(|b| b.is_ascii_digit()) {
                    return Err(CompileError::new(
                        start,
                        CompileErrorKind::Syntax,
                        "leading zeros not allowed",
                    ));
                }
                Ok(0)
            }
            Some(b'1'..=b'9') => {
                let mut val = 0i64;
                while let Some(b) = self.peek().filter(u8::is_ascii_digit) {
                    self.pos += 1;
                    val = val
                        .checked_mul(10)
                        .and_then(|v| v.checked_add(i64::from(b - b'0')))
                        .filter(|&v| v <= MAX_SAFE_INT)
                        .ok_or_else(|| {
                            CompileError::new(
                                start,
                                CompileErrorKind::Syntax,
                                "integer out of range",
                            )
                        })?;
                }
                Ok(if neg { -val } else { val })
            }
            _ => Err(self.syn("expected integer")),
        }
    }

    fn parse_str(&mut self) -> Result<String, CompileError> {
        let q = self
            .peek()
            .filter(|&b| b == b'\'' || b == b'"')
            .ok_or_else(|| self.syn("expected string"))?;
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == q {
                self.pos += 1;
                return Ok(out);
            }
            if b < 0x20 {
                return Err(self.syn("unescaped control character"));
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = self.peek().ok_or_else(|| self.syn("unterminated escape"))?;
                self.pos += 1;
                match esc {
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'"' if q == b'"' => out.push('"'),
                    b'\'' if q == b'\'' => out.push('\''),
                    b'u' => out.push(self.parse_unicode_esc()?),
                    _ => return Err(self.syn("invalid escape sequence")),
                }
                continue;
            }
            let ch = self.src[self.pos..].chars().next().unwrap();
            out.push(ch);
            self.pos += ch.len_utf8();
        }
        Err(self.syn("unterminated string literal"))
    }

    fn parse_unicode_esc(&mut self) -> Result<char, CompileError> {
        let hi = self.parse_hex4()?;
        let cp = if (0xD800..=0xDBFF).contains(&hi) {
            if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                return Err(self.syn("lone high surrogate"));
            }
            self.pos += 2;
            let lo = self.parse_hex4()?;
            if !(0xDC00..=0xDFFF).contains(&lo) {
                return Err(self.syn("invalid low surrogate"));
            }
            0x10000 + (((u32::from(hi) - 0xD800) << 10) | (u32::from(lo) - 0xDC00))
        } else if (0xDC00..=0xDFFF).contains(&hi) {
            return Err(self.syn("lone low surrogate"));
        } else {
            u32::from(hi)
        };
        char::from_u32(cp).ok_or_else(|| self.syn("invalid unicode escape"))
    }

    fn parse_hex4(&mut self) -> Result<u16, CompileError> {
        if self.pos + 4 > self.bytes.len() {
            return Err(self.syn("incomplete \\uXXXX escape"));
        }
        let mut val = 0u16;
        for _ in 0..4 {
            let d = hex_nib(self.bytes[self.pos]).ok_or_else(|| self.syn("invalid hex digit"))?;
            self.pos += 1;
            val = (val << 4) | u16::from(d);
        }
        Ok(val)
    }

    // Filter expressions (RFC 9535 §2.3.5 + Errata 8343 & 8352).
    fn parse_or(&mut self, allow_bare: bool) -> Result<(NavPred, ExprType), CompileError> {
        self.parse_logic(allow_bare, false)
    }

    fn parse_logic(
        &mut self,
        allow_bare: bool,
        is_and: bool,
    ) -> Result<(NavPred, ExprType), CompileError> {
        self.enter()?;
        let (mut lhs, mut ty) = if is_and {
            self.parse_basic(allow_bare)?
        } else {
            self.parse_logic(allow_bare, true)?
        };
        let tok = if is_and { b"&&" } else { b"||" };
        loop {
            let saved = self.pos;
            self.skip_s();
            if self.bytes.get(self.pos..self.pos + 2) == Some(tok.as_slice()) {
                if ty == ExprType::Value {
                    self.depth -= 1;
                    return Err(self.sem("ValueType operand in logical operator"));
                }
                self.pos += 2;
                self.skip_s();
                let (rhs, rty) = if is_and {
                    self.parse_basic(false)?
                } else {
                    self.parse_logic(false, true)?
                };
                if rty == ExprType::Value {
                    self.depth -= 1;
                    return Err(self.sem("ValueType operand in logical operator"));
                }
                lhs = if is_and {
                    NavPred::And(Box::new(lhs), Box::new(rhs))
                } else {
                    NavPred::Or(Box::new(lhs), Box::new(rhs))
                };
                ty = ExprType::Logical;
            } else {
                self.pos = saved;
                break;
            }
        }
        self.depth -= 1;
        Ok((lhs, ty))
    }

    fn parse_basic(&mut self, allow_bare: bool) -> Result<(NavPred, ExprType), CompileError> {
        self.enter()?;
        let res = self.parse_basic_inner(allow_bare);
        self.depth -= 1;
        res
    }

    fn parse_basic_inner(&mut self, allow_bare: bool) -> Result<(NavPred, ExprType), CompileError> {
        let neg = self.peek() == Some(b'!');
        if neg {
            self.pos += 1;
            self.skip_s();
        }
        let c = self
            .peek()
            .ok_or_else(|| self.syn("unexpected end of filter"))?;
        if c == b'(' {
            self.pos += 1;
            self.skip_s();
            let (inner, ty) = self.parse_or(false)?;
            if ty == ExprType::Value {
                return Err(self.sem("ValueType inside parens"));
            }
            self.skip_s();
            if self.peek() != Some(b')') {
                return Err(self.syn("expected ')'"));
            }
            self.pos += 1;
            return Ok((
                if neg {
                    NavPred::Not(Box::new(inner))
                } else {
                    inner
                },
                ExprType::Logical,
            ));
        }
        if c == b'$' || c == b'@' {
            self.pos += 1;
            let (plan, singular) = self.parse_query(c == b'$')?;
            if !neg && let Some(op) = self.try_cmp_op() {
                if !singular {
                    return Err(self.sem("non-singular query in comparison"));
                }
                self.skip_s();
                let rhs = self.parse_comparable()?;
                return Ok((
                    NavPred::CmpJson(
                        op,
                        Box::new(NavPred::Query {
                            plan,
                            singular: true,
                        }),
                        Box::new(rhs),
                    ),
                    ExprType::Logical,
                ));
            }
            let q = NavPred::Query { plan, singular };
            return Ok(if neg {
                (NavPred::Not(Box::new(q)), ExprType::Logical)
            } else {
                (q, ExprType::Nodes)
            });
        }
        if !neg && self.starts_literal() {
            let lit = self.parse_literal()?;
            if let Some(op) = self.try_cmp_op() {
                self.skip_s();
                return Ok((
                    NavPred::CmpJson(op, Box::new(lit), Box::new(self.parse_comparable()?)),
                    ExprType::Logical,
                ));
            }
            return if allow_bare {
                Ok((lit, ExprType::Value))
            } else {
                Err(self.syn("bare literal not allowed as test"))
            };
        }
        if c.is_ascii_lowercase() && (!neg || !self.starts_kw_literal()) {
            let (f, ty) = self.parse_func()?;
            if neg {
                if ty == ExprType::Value {
                    return Err(self.sem("cannot negate ValueType function"));
                }
                return Ok((NavPred::Not(Box::new(f)), ExprType::Logical));
            }
            if let Some(op) = self.try_cmp_op() {
                if ty != ExprType::Value {
                    return Err(self.sem("comparison requires ValueType function"));
                }
                self.skip_s();
                return Ok((
                    NavPred::CmpJson(op, Box::new(f), Box::new(self.parse_comparable()?)),
                    ExprType::Logical,
                ));
            }
            if !allow_bare && ty == ExprType::Value {
                return Err(self.sem("ValueType function cannot be bare test"));
            }
            return Ok((f, ty));
        }
        Err(self.syn("unexpected token in filter"))
    }

    fn parse_comparable(&mut self) -> Result<NavPred, CompileError> {
        match self.peek() {
            Some(c @ (b'$' | b'@')) => {
                self.pos += 1;
                let (plan, singular) = self.parse_query(c == b'$')?;
                if !singular {
                    return Err(self.sem("non-singular query in comparison"));
                }
                Ok(NavPred::Query {
                    plan,
                    singular: true,
                })
            }
            Some(_) if self.starts_literal() => self.parse_literal(),
            Some(c) if c.is_ascii_lowercase() => {
                let (f, ty) = self.parse_func()?;
                if ty != ExprType::Value {
                    return Err(self.sem("comparison requires ValueType function"));
                }
                Ok(f)
            }
            _ => Err(self.syn("expected comparable expression")),
        }
    }

    fn try_cmp_op(&mut self) -> Option<NavCmpOp> {
        let saved = self.pos;
        self.skip_s();
        let op = match self.bytes.get(self.pos..self.pos + 2) {
            Some(b"==") => {
                self.pos += 2;
                Some(NavCmpOp::Eq)
            }
            Some(b"!=") => {
                self.pos += 2;
                Some(NavCmpOp::Ne)
            }
            Some(b"<=") => {
                self.pos += 2;
                Some(NavCmpOp::Le)
            }
            Some(b">=") => {
                self.pos += 2;
                Some(NavCmpOp::Ge)
            }
            _ => match self.peek() {
                Some(b'<') => {
                    self.pos += 1;
                    Some(NavCmpOp::Lt)
                }
                Some(b'>') => {
                    self.pos += 1;
                    Some(NavCmpOp::Gt)
                }
                _ => None,
            },
        };
        if op.is_none() {
            self.pos = saved;
        }
        op
    }

    fn starts_kw_literal(&self) -> bool {
        let rest = &self.bytes[self.pos..];
        [b"true".as_slice(), b"false", b"null"].iter().any(|kw| {
            rest.starts_with(kw)
                && !rest
                    .get(kw.len())
                    .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_')
        })
    }

    fn starts_literal(&self) -> bool {
        matches!(self.peek(), Some(b'\'' | b'"' | b'-' | b'0'..=b'9')) || self.starts_kw_literal()
    }

    fn parse_literal(&mut self) -> Result<NavPred, CompileError> {
        match self.peek() {
            Some(b'\'' | b'"') => Ok(NavPred::String(self.parse_str()?)),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(b't') if self.bytes[self.pos..].starts_with(b"true") => {
                self.pos += 4;
                Ok(NavPred::Bool(true))
            }
            Some(b'f') if self.bytes[self.pos..].starts_with(b"false") => {
                self.pos += 5;
                Ok(NavPred::Bool(false))
            }
            Some(b'n') if self.bytes[self.pos..].starts_with(b"null") => {
                self.pos += 4;
                Ok(NavPred::Null)
            }
            _ => Err(self.syn("expected literal")),
        }
    }

    fn parse_number(&mut self) -> Result<NavPred, CompileError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if self.peek().is_some_and(|b| b.is_ascii_digit()) {
                    return Err(self.syn("leading zero"));
                }
            }
            Some(b'1'..=b'9') => {
                while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                    self.pos += 1;
                }
            }
            _ => return Err(self.syn("invalid number")),
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            let p = self.pos;
            while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                self.pos += 1;
            }
            if self.pos == p {
                return Err(self.syn("expected fraction digits"));
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let p = self.pos;
            while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                self.pos += 1;
            }
            if self.pos == p {
                return Err(self.syn("expected exponent digits"));
            }
        }
        let raw = &self.src[start..self.pos];
        if !is_float
            && raw != "-0"
            && let Ok(i) = raw.parse::<i64>()
        {
            return Ok(NavPred::Int(i));
        }
        raw.parse::<f64>()
            .map(NavPred::Number)
            .map_err(|_| self.syn("invalid float"))
    }

    fn parse_func(&mut self) -> Result<(NavPred, ExprType), CompileError> {
        let start = self.pos;
        while self
            .peek()
            .is_some_and(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
        {
            self.pos += 1;
        }
        let name = &self.src[start..self.pos];
        if self.peek() != Some(b'(') {
            return Err(self.syn("expected '(' immediately after function name"));
        }
        self.pos += 1;
        let (func, ret, sig): (JsonPathFunc, ExprType, &[ExprType]) = match name {
            "length" => (JsonPathFunc::Length, ExprType::Value, &[ExprType::Value]),
            "count" => (JsonPathFunc::Count, ExprType::Value, &[ExprType::Nodes]),
            "match" => (
                JsonPathFunc::Match,
                ExprType::Logical,
                &[ExprType::Value, ExprType::Value],
            ),
            "search" => (
                JsonPathFunc::Search,
                ExprType::Logical,
                &[ExprType::Value, ExprType::Value],
            ),
            "value" => (JsonPathFunc::Value, ExprType::Value, &[ExprType::Nodes]),
            _ => {
                return Err(CompileError::new(
                    start,
                    CompileErrorKind::Semantic,
                    "unknown JSONPath function",
                ));
            }
        };
        self.skip_s();
        let mut args = Vec::with_capacity(sig.len());
        if self.peek() != Some(b')') {
            loop {
                let (mut a, aty) = self.parse_or(true)?;
                if let Some(&want) = sig.get(args.len()) {
                    let ok = match (want, aty) {
                        (ExprType::Value, ExprType::Value)
                        | (ExprType::Nodes, ExprType::Nodes)
                        | (ExprType::Logical, ExprType::Logical | ExprType::Nodes) => true,
                        (ExprType::Value, ExprType::Nodes) => {
                            matches!(a, NavPred::Query { singular: true, .. })
                        }
                        _ => false,
                    };
                    if !ok {
                        return Err(self.sem("function argument type mismatch"));
                    }
                    if want == ExprType::Value
                        && let NavPred::Query { singular, .. } = &mut a
                    {
                        *singular = true;
                    }
                }
                args.push(a);
                self.skip_s();
                match self.peek() {
                    Some(b',') => {
                        self.pos += 1;
                        self.skip_s();
                    }
                    Some(b')') => break,
                    _ => return Err(self.syn("expected ',' or ')'")),
                }
            }
        }
        self.pos += 1;
        if args.len() != sig.len() {
            return Err(CompileError::new(
                start,
                CompileErrorKind::Semantic,
                "wrong argument count",
            ));
        }
        let expr = match func {
            JsonPathFunc::Match | JsonPathFunc::Search => NavPred::IRegexpMatch {
                input: Box::new(args.remove(0)),
                pattern: Box::new(args.remove(0)),
                anchored: func == JsonPathFunc::Match,
            },
            _ => NavPred::JsonPathFunc(func, args),
        };
        Ok((expr, ret))
    }
}
