//! Direct-cursor recursive-descent parser for `~peg` grammars (`no_std + alloc`, `#![forbid(unsafe_code)]`).

use alloc::boxed::Box;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::ir::auto::{
    CharClass, CoerceKind, ConstVal, FirstSet, GrokError, RegexSpec, expand_grok_pattern,
    is_valid_capture_name, split_grok_body,
};
use crate::lang::{CompileError, CompileErrorKind, hex_nib};

use super::PegCompileOptions;

pub(super) const MAX_RULES: usize = 512;
pub(super) const MAX_NESTING: usize = 64;
pub(super) const MAX_REPEAT: u32 = 1024;
const ERR_LEX_OBJ: &str = "field captures and '{ ... }' require '<-'";

#[derive(Debug, Clone)]
pub(super) struct AstGrammar {
    pub rules: Vec<AstRule>,
    pub classes: Vec<CharClass>,
    pub entry_rule: u16,
    pub skip_rule: Option<u16>,
}
#[derive(Debug, Clone)]
pub(super) struct AstRule {
    pub name: String,
    pub offset: usize,
    pub is_lexical: bool,
    pub is_silent: bool,
    pub body: AstNode,
}
#[derive(Debug, Clone)]
pub(super) struct AstNode {
    pub kind: AstKind,
    pub offset: usize,
    pub first: FirstSet,
}
#[derive(Debug, Clone)]
pub(super) enum AstKind {
    Lit(String),
    Class(u32),
    Any,
    Regex(RegexSpec),
    Call(String, u16),
    Seq(Vec<AstNode>),
    Choice(Vec<AstNode>),
    Repeat(Box<AstNode>, u32, Option<u32>),
    And(Box<AstNode>),
    Not(Box<AstNode>),
    Cut,
    Obj(Box<AstNode>),
    Arr(Box<AstNode>),
    Capture(Box<AstNode>),
    Field(String, Box<AstNode>, CoerceKind),
    ConstField(String, ConstVal),
    Coerce(Box<AstNode>, CoerceKind),
}

const fn syn(o: usize, m: &'static str) -> CompileError {
    CompileError::new(o, CompileErrorKind::Syntax, m)
}
const fn sem(o: usize, m: &'static str) -> CompileError {
    CompileError::new(o, CompileErrorKind::Semantic, m)
}
const fn dep(o: usize) -> CompileError {
    CompileError::new(o, CompileErrorKind::Depth, "nesting depth exceeded")
}
fn nd(kind: AstKind, offset: usize) -> AstNode {
    AstNode {
        kind,
        offset,
        first: FirstSet::EMPTY,
    }
}
const fn is_id0(c: u8) -> bool {
    c.is_ascii_alphabetic() || c == b'_'
}
const fn is_idc(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_'
}
fn step_ch(s: &str, i: usize) -> usize {
    i + s[i..].chars().next().map_or(1, char::len_utf8)
}
fn step_esc(s: &str, i: usize) -> Option<usize> {
    Some(i + 1 + s.get(i + 1..)?.chars().next()?.len_utf8())
}

struct Cursor<'a> {
    src: &'a str,
    b: &'a [u8],
    opts: &'a PegCompileOptions,
    pos: usize,
    depth: usize,
    in_lex: bool,
    in_obj: bool,
    classes: Vec<CharClass>,
}

pub(super) fn parse_grammar(
    src: &str,
    opts: &PegCompileOptions,
) -> Result<AstGrammar, CompileError> {
    let mut p = Cursor {
        src,
        b: src.as_bytes(),
        opts,
        pos: 0,
        depth: 0,
        in_lex: false,
        in_obj: false,
        classes: Vec::new(),
    };
    let (mut rules, mut entry_rule, mut skip_rule) = (Vec::<AstRule>::new(), None, None);
    while {
        p.skip_ws();
        p.pos < p.b.len()
    } {
        if rules.len() >= MAX_RULES {
            return Err(sem(p.pos, "rule limit exceeded"));
        }
        let (off, is_skip) = (p.pos, p.eat(b"%skip"));
        let name = if is_skip {
            if p.peek().is_some_and(is_idc) {
                return Err(syn(off, "unknown directive"));
            }
            String::from("%skip")
        } else {
            p.read_ident()
                .ok_or_else(|| syn(off, "expected rule"))?
                .to_string()
        };
        p.skip_ws();
        let is_lexical = if p.eat(b"<-") {
            if is_skip {
                return Err(syn(off, "%skip must use ':='"));
            }
            false
        } else if p.eat(b":=") {
            true
        } else {
            return Err(syn(p.pos, "expected '<-' or ':='"));
        };
        if rules.iter().any(|r| r.name == name) {
            return Err(sem(off, "duplicate PEG rule"));
        }
        (p.in_lex, p.in_obj) = (is_lexical, false);
        let body = p.parse_choice()?;
        p.skip_ws();
        p.eat(b";");
        let idx = rules.len() as u16;
        let is_silent = is_skip || name.starts_with('_');
        rules.push(AstRule {
            name,
            offset: off,
            is_lexical,
            is_silent,
            body,
        });
        if is_skip {
            skip_rule = Some(idx);
        } else if entry_rule.is_none() {
            entry_rule = Some(idx);
        }
    }
    let entry_rule = entry_rule.ok_or_else(|| syn(0, "empty PEG grammar"))?;
    Ok(AstGrammar {
        rules,
        classes: p.classes,
        entry_rule,
        skip_rule,
    })
}

impl<'a> Cursor<'a> {
    fn peek(&self) -> Option<u8> {
        self.b.get(self.pos).copied()
    }
    fn eat(&mut self, s: &[u8]) -> bool {
        let ok = self.b[self.pos..].starts_with(s);
        if ok {
            self.pos += s.len();
        }
        ok
    }
    fn ws_end(&self, mut i: usize) -> usize {
        while let Some(&c) = self.b.get(i) {
            if matches!(c, b' ' | b'\t' | b'\r' | b'\n') {
                i += 1;
            } else if c == b'#' {
                i = memchr::memchr(b'\n', &self.b[i..]).map_or(self.b.len(), |r| i + r);
            } else {
                break;
            }
        }
        i
    }
    fn skip_ws(&mut self) -> bool {
        let n = self.ws_end(self.pos);
        let m = n > self.pos;
        self.pos = n;
        m
    }
    fn read_ident(&mut self) -> Option<&'a str> {
        let s = self.pos;
        if !self.peek().is_some_and(is_id0) {
            return None;
        }
        self.pos += 1;
        while self.peek().is_some_and(is_idc) {
            self.pos += 1;
        }
        Some(&self.src[s..self.pos])
    }
    fn at_seq_end(&self) -> bool {
        let i = self.ws_end(self.pos);
        let Some(&c) = self.b.get(i) else { return true };
        let at_skip =
            self.b[i..].starts_with(b"%skip") && !self.b.get(i + 5).copied().is_some_and(is_idc);
        if matches!(c, b'/' | b';' | b')' | b'}' | b']' | b'>') || at_skip {
            return true;
        }
        if !is_id0(c) {
            return false;
        }
        let mut j = i + 1;
        while self.b.get(j).copied().is_some_and(is_idc) {
            j += 1;
        }
        let j = self.ws_end(j);
        self.b[j..].starts_with(b"<-") || self.b[j..].starts_with(b":=")
    }

    fn parse_choice(&mut self) -> Result<AstNode, CompileError> {
        if self.depth >= MAX_NESTING {
            return Err(dep(self.pos));
        }
        self.depth += 1;
        self.skip_ws();
        let off = self.pos;
        let res = (|| {
            let first = self.parse_seq()?;
            let mut alts = Vec::new();
            while {
                self.skip_ws();
                self.eat(b"/")
            } {
                if alts.is_empty() {
                    alts.push(first.clone());
                }
                alts.push(self.parse_seq()?);
            }
            Ok(if alts.is_empty() {
                first
            } else {
                nd(AstKind::Choice(alts), off)
            })
        })();
        self.depth -= 1;
        res
    }

    fn parse_seq(&mut self) -> Result<AstNode, CompileError> {
        self.skip_ws();
        let off = self.pos;
        if self.at_seq_end() && self.peek() != Some(b'/') {
            return Err(syn(off, "expected expression"));
        }
        let mut terms: Vec<AstNode> = Vec::with_capacity(4);
        while !self.at_seq_end() || (terms.is_empty() && self.peek() == Some(b'/')) {
            self.skip_ws();
            let mut term = self.parse_term()?;
            if let Some((k, coff)) = self.try_coerce()? {
                let s = terms.iter().any(|t| {
                    matches!(
                        t.kind,
                        AstKind::Field(..)
                            | AstKind::ConstField(..)
                            | AstKind::Obj(_)
                            | AstKind::Arr(_)
                            | AstKind::Coerce(..)
                    )
                });
                if !self.in_obj && self.at_seq_end() && !terms.is_empty() && !s {
                    terms.push(term);
                    let seq = Box::new(nd(AstKind::Seq(terms), off));
                    return Ok(nd(AstKind::Coerce(seq, k), coff));
                }
                term = nd(AstKind::Coerce(Box::new(term), k), coff);
            }
            terms.push(term);
            if self.in_obj {
                let s = self.pos;
                self.skip_ws();
                if !self.eat(b",") {
                    self.pos = s;
                }
            }
        }
        Ok(if terms.len() == 1 {
            terms.pop().unwrap()
        } else {
            nd(AstKind::Seq(terms), off)
        })
    }

    fn try_coerce(&mut self) -> Result<Option<(CoerceKind, usize)>, CompileError> {
        let s = self.pos;
        self.skip_ws();
        if !self.eat(b":") {
            self.pos = s;
            return Ok(None);
        }
        self.skip_ws();
        let name = self
            .read_ident()
            .ok_or_else(|| syn(s, "expected coercion"))?;
        let k = CoerceKind::from_name(name).ok_or_else(|| sem(s, "unknown coercion"))?;
        Ok(Some((k, s)))
    }

    fn parse_term(&mut self) -> Result<AstNode, CompileError> {
        self.skip_ws();
        let off = self.pos;
        if self.eat(b"^") || (self.peek() == Some(b'~') && !self.b[self.pos..].starts_with(b"~r/"))
        {
            self.pos = self.pos.max(off + 1);
            return Ok(nd(AstKind::Cut, off));
        }
        if matches!(self.peek(), Some(b'&' | b'!')) {
            let and = self.b[self.pos] == b'&';
            self.pos += 1;
            let c = Box::new(self.parse_postfix(false)?);
            return Ok(nd(
                if and {
                    AstKind::And(c)
                } else {
                    AstKind::Not(c)
                },
                off,
            ));
        }
        if self.peek().is_some_and(is_id0) {
            let saved = self.pos;
            let id = self.read_ident().unwrap().to_string();
            let spaced = self.skip_ws();
            if self.eat(b"=") {
                if self.in_lex {
                    return Err(sem(off, ERR_LEX_OBJ));
                }
                return Ok(nd(AstKind::ConstField(id, self.parse_const_val()?), off));
            }
            if self.eat(b":") && self.peek() != Some(b'=') {
                let s2 = self.pos;
                let is_c = (spaced || self.in_lex)
                    && !self.skip_ws()
                    && self.read_ident().and_then(CoerceKind::from_name).is_some();
                self.pos = s2;
                if !is_c {
                    if self.in_lex {
                        return Err(sem(off, ERR_LEX_OBJ));
                    }
                    let val = self.parse_postfix(true)?;
                    let (c, k) = match val.kind {
                        AstKind::Coerce(c, k) => (*c, k),
                        _ => (val, CoerceKind::None),
                    };
                    return Ok(nd(AstKind::Field(id, Box::new(c), k), off));
                }
            }
            self.pos = saved;
        }
        self.parse_postfix(false)
    }

    fn read_repeat(&mut self) -> Result<Option<(usize, u32, Option<u32>)>, CompileError> {
        let saved = self.pos;
        self.skip_ws();
        let off = self.pos;
        let b = match self.peek() {
            Some(b'?') => {
                self.pos += 1;
                (0, Some(1))
            }
            Some(b'*') => {
                self.pos += 1;
                (0, None)
            }
            Some(b'+') => {
                self.pos += 1;
                (1, None)
            }
            Some(b'{') => {
                self.pos += 1;
                self.skip_ws();
                if !self.peek().is_some_and(|c| c.is_ascii_digit()) {
                    self.pos = saved;
                    return Ok(None);
                }
                let lo = self.read_u32()?;
                self.skip_ws();
                let hi = if !self.eat(b",") {
                    Some(lo)
                } else {
                    self.skip_ws();
                    if self.peek() == Some(b'}') {
                        None
                    } else {
                        let h = self.read_u32()?;
                        if h < lo {
                            return Err(sem(off, "repeat hi < lo"));
                        }
                        Some(h)
                    }
                };
                self.skip_ws();
                if !self.eat(b"}") {
                    return Err(syn(self.pos, "expected '}'"));
                }
                (lo, hi)
            }
            _ => {
                self.pos = saved;
                return Ok(None);
            }
        };
        Ok(Some((off, b.0, b.1)))
    }

    fn parse_postfix(&mut self, allow_coerce: bool) -> Result<AstNode, CompileError> {
        let (mut expr, mut reps) = (self.parse_primary()?, 0usize);
        while let Some((off, min, max)) = self.read_repeat()? {
            reps += 1;
            if self.depth + reps > MAX_NESTING {
                return Err(dep(off));
            }
            expr = nd(AstKind::Repeat(Box::new(expr), min, max), off);
        }
        if allow_coerce && let Some((k, coff)) = self.try_coerce()? {
            expr = nd(AstKind::Coerce(Box::new(expr), k), coff);
        }
        Ok(expr)
    }

    fn parse_primary(&mut self) -> Result<AstNode, CompileError> {
        self.skip_ws();
        let off = self.pos;
        let k = match self.peek() {
            Some(b'\'' | b'"') => AstKind::Lit(self.read_string()?),
            Some(b'[') => AstKind::Class(self.read_char_class()?),
            Some(b'.') => {
                self.pos += 1;
                AstKind::Any
            }
            Some(b'~') if self.b[self.pos..].starts_with(b"~r/") => {
                self.pos += 2;
                AstKind::Regex(self.read_slash_regex()?)
            }
            Some(b'/') => AstKind::Regex(self.read_slash_regex()?),
            Some(b'%') if self.eat(b"%{") => return self.read_grok_atom(off),
            Some(b'(') if self.eat(b"(?<") => return self.read_named_group(off),
            Some(b'(') => return self.parse_delim(b"(", b")", false, false),
            Some(b'{') => {
                if self.in_lex {
                    return Err(sem(off, ERR_LEX_OBJ));
                }
                AstKind::Obj(Box::new(self.parse_delim(b"{", b"}", true, false)?))
            }
            Some(b'@') if self.b[self.pos..].starts_with(b"@[") => {
                AstKind::Arr(Box::new(self.parse_delim(b"@[", b"]", false, false)?))
            }
            Some(b'<') => AstKind::Capture(Box::new(self.parse_delim(b"<", b">", false, true)?)),
            Some(c) if is_id0(c) => AstKind::Call(self.read_ident().unwrap().to_string(), 0),
            _ => return Err(syn(off, "unexpected token")),
        };
        Ok(nd(k, off))
    }

    fn read_named_group(&mut self, off: usize) -> Result<AstNode, CompileError> {
        if self.in_lex {
            return Err(sem(off, ERR_LEX_OBJ));
        }
        let end = self.src[self.pos..]
            .find('>')
            .ok_or_else(|| syn(off, "unterminated '(?<name>'"))?;
        let hdr = &self.src[self.pos..self.pos + end];
        self.pos += end + 1;
        let (name, ty) = hdr
            .split_once(':')
            .map_or((hdr, None), |(n, t)| (n, Some(t)));
        let c = opt_coerce(ty, off)?;
        if !is_valid_capture_name(name) {
            return Err(syn(off, "invalid capture name"));
        }
        let inner = self.parse_choice()?;
        self.skip_ws();
        if !self.eat(b")") {
            return Err(syn(self.pos, "expected ')'"));
        }
        Ok(nd(
            AstKind::Field(name.to_string(), Box::new(inner), c),
            off,
        ))
    }

    fn parse_delim(
        &mut self,
        open: &[u8],
        close: &[u8],
        obj: bool,
        lex: bool,
    ) -> Result<AstNode, CompileError> {
        self.pos += open.len();
        let saved = (self.in_obj, self.in_lex);
        (self.in_obj, self.in_lex) = (obj, self.in_lex | lex);
        let inner = self.parse_choice();
        (self.in_obj, self.in_lex) = saved;
        let inner = inner?;
        self.skip_ws();
        if !self.eat(close) {
            return Err(syn(self.pos, "unclosed delimiter"));
        }
        Ok(inner)
    }

    fn read_u32(&mut self) -> Result<u32, CompileError> {
        let s = self.pos;
        while self.peek().is_some_and(|c| c.is_ascii_digit()) {
            self.pos += 1;
        }
        self.src[s..self.pos]
            .parse::<u32>()
            .ok()
            .filter(|&v| v <= MAX_REPEAT)
            .ok_or_else(|| sem(s, "repeat out of bounds"))
    }

    fn parse_const_val(&mut self) -> Result<ConstVal, CompileError> {
        self.skip_ws();
        let off = self.pos;
        match self.peek() {
            Some(b'\'' | b'"') => Ok(ConstVal::Str(self.read_string()?)),
            Some(c) if is_id0(c) => match self.read_ident().unwrap() {
                "true" => Ok(ConstVal::Bool(true)),
                "false" => Ok(ConstVal::Bool(false)),
                "null" => Ok(ConstVal::Null),
                _ => Err(syn(off, "expected literal")),
            },
            Some(c) if c.is_ascii_digit() || c == b'-' => {
                self.pos += usize::from(c == b'-');
                while self.peek().is_some_and(|x| {
                    x.is_ascii_digit() || matches!(x, b'.' | b'e' | b'E' | b'+' | b'-')
                }) {
                    self.pos += 1;
                }
                let s = &self.src[off..self.pos];
                s.parse()
                    .map(ConstVal::Int)
                    .or_else(|_| s.parse().map(ConstVal::Float))
                    .map_err(|_| syn(off, "invalid number"))
            }
            _ => Err(syn(off, "expected literal")),
        }
    }

    fn read_grok_atom(&mut self, off: usize) -> Result<AstNode, CompileError> {
        let rel = self.src[self.pos..]
            .find('}')
            .ok_or_else(|| syn(off, "unterminated '%{...}'"))?;
        let body = &self.src[self.pos..self.pos + rel];
        self.pos += rel + 1;
        let (frag, name, ty) = split_grok_body(body).ok_or_else(|| syn(off, "invalid Grok"))?;
        if let Some(n) = name {
            if self.in_lex {
                return Err(sem(off, ERR_LEX_OBJ));
            }
            if !is_valid_capture_name(n) {
                return Err(syn(off, "invalid capture name"));
            }
        }
        let coerce = opt_coerce(ty, off)?;
        let lk = |n: &str| self.opts.custom_grok.get(n).map(String::as_str);
        let pat = alloc::format!("%{{{frag}}}");
        let exp = expand_grok_pattern(
            &pat,
            &lk,
            self.opts.max_grok_depth,
            self.opts.max_grok_bytes,
        )
        .map_err(|e| sem(off, grok_err_msg(&e)))?;
        let re = nd(
            AstKind::Regex(RegexSpec {
                pattern: exp.pattern,
                ..Default::default()
            }),
            off,
        );
        Ok(match (name, coerce) {
            (Some(n), c) => nd(AstKind::Field(n.to_string(), Box::new(re), c), off),
            (None, c) if c != CoerceKind::None => nd(AstKind::Coerce(Box::new(re), c), off),
            _ => re,
        })
    }

    fn read_slash_regex(&mut self) -> Result<RegexSpec, CompileError> {
        let (off, mut i, mut cls, mut cs, mut pdepth) =
            (self.pos, self.pos + 1, false, false, 0usize);
        let mut pat = String::new();
        while i < self.b.len() {
            let c = self.b[i];
            if c == b'\\' {
                let next_i = step_esc(self.src, i).ok_or_else(|| syn(off, "unterminated regex"))?;
                if !cls && self.b.get(i + 1) == Some(&b'/') {
                    pat.push('/');
                } else {
                    pat.push_str(&self.src[i..next_i]);
                }
                (cs, i) = (false, next_i);
            } else if cls {
                let next_i = step_ch(self.src, i);
                pat.push_str(&self.src[i..next_i]);
                (cls, cs, i) = (c != b']' || cs, false, next_i);
            } else if c == b'[' {
                (cls, cs) = (true, true);
                pat.push('[');
                i += 1;
                if self.b.get(i) == Some(&b'^') {
                    pat.push('^');
                    i += 1;
                }
            } else if c == b'(' {
                pdepth += 1;
                if self.depth + pdepth > MAX_NESTING {
                    return Err(dep(i));
                }
                pat.push('(');
                i += 1;
            } else if c == b')' {
                pdepth = pdepth.saturating_sub(1);
                pat.push(')');
                i += 1;
            } else if c == b'/' {
                let (fl, mut fh) = (i + 1, i + 1);
                while fh < self.b.len() && self.b[fh].is_ascii_alphabetic() {
                    fh += 1;
                }
                self.pos = fh;
                let mut sp = RegexSpec {
                    pattern: pat,
                    ..Default::default()
                };
                for (k, f) in self.b[fl..fh].iter().enumerate() {
                    match f {
                        b'i' => sp.case_insensitive = true,
                        b'm' => sp.multiline = true,
                        b's' => sp.dot_all = true,
                        b'u' => sp.unicode = true,
                        _ => return Err(syn(fl + k, "unknown regex flag")),
                    }
                }
                return Ok(sp);
            } else {
                let next_i = step_ch(self.src, i);
                pat.push_str(&self.src[i..next_i]);
                i = next_i;
            }
        }
        Err(syn(off, "unterminated regex"))
    }

    fn read_string(&mut self) -> Result<String, CompileError> {
        let (off, q, mut i, mut out) = (self.pos, self.b[self.pos], self.pos + 1, String::new());
        while i < self.b.len() {
            if self.b[i] == b'\\' {
                let (c, n) = decode_escape(self.src, i + 1).map_err(|m| syn(i, m))?;
                out.push(c);
                i = n;
            } else if self.b[i] == q {
                if q == b'\'' && self.b.get(i + 1) == Some(&b'\'') {
                    out.push('\'');
                    i += 2;
                    continue;
                }
                self.pos = i + 1;
                return Ok(out);
            } else {
                let c = self.src[i..].chars().next().unwrap();
                out.push(c);
                i += c.len_utf8();
            }
        }
        Err(syn(off, "unterminated string"))
    }

    fn read_char_class(&mut self) -> Result<u32, CompileError> {
        let (off, negated) = (self.pos, self.b.get(self.pos + 1) == Some(&b'^'));
        let start = self.pos + 1 + usize::from(negated);
        let (mut i, mut cc) = (
            start,
            CharClass {
                negated,
                ..Default::default()
            },
        );
        while i < self.b.len() {
            if self.b[i] == b']' && i > start {
                cc.raw = self.src[off..=i].to_string();
                self.pos = i + 1;
                self.classes.push(cc);
                return Ok((self.classes.len() - 1) as u32);
            }
            let (a1, n1) = parse_class_atom(self.src, i).map_err(|m| syn(i, m))?;
            match a1 {
                ClassAtom::Short(code) => {
                    class_add_shorthand(&mut cc, code);
                    i = n1;
                }
                ClassAtom::Char(r1)
                    if self.b.get(n1) == Some(&b'-')
                        && self.b.get(n1 + 1).is_some_and(|&x| x != b']') =>
                {
                    let (ClassAtom::Char(r2), n2) =
                        parse_class_atom(self.src, n1 + 1).map_err(|m| syn(n1 + 1, m))?
                    else {
                        return Err(syn(n1, "shorthand in range"));
                    };
                    if r1 > r2 {
                        return Err(syn(i, "invalid class range"));
                    }
                    class_add_range(&mut cc, r1, r2);
                    i = n2;
                }
                ClassAtom::Char(r1) => {
                    class_add_range(&mut cc, r1, r1);
                    i = n1;
                }
            }
        }
        Err(syn(off, "unterminated class"))
    }
}

fn opt_coerce(ty: Option<&str>, off: usize) -> Result<CoerceKind, CompileError> {
    ty.map_or(Ok(CoerceKind::None), |t| {
        CoerceKind::from_name(t).ok_or_else(|| sem(off, "unknown type"))
    })
}
enum ClassAtom {
    Char(char),
    Short(u8),
}

fn parse_class_atom(raw: &str, i: usize) -> Result<(ClassAtom, usize), &'static str> {
    if raw.as_bytes()[i] == b'\\' {
        let &ch = raw.as_bytes().get(i + 1).ok_or("unterminated escape")?;
        return match ch {
            b'd' | b'D' | b's' | b'S' | b'w' | b'W' => Ok((ClassAtom::Short(ch), i + 2)),
            b']' | b'-' | b'^' | b'[' | b'{' | b'}' => Ok((ClassAtom::Char(ch as char), i + 2)),
            _ => decode_escape(raw, i + 1).map(|(c, n)| (ClassAtom::Char(c), n)),
        };
    }
    let c = raw[i..].chars().next().unwrap();
    Ok((ClassAtom::Char(c), i + c.len_utf8()))
}

fn read_hex_n(b: &[u8], i: usize, n: usize) -> Option<u32> {
    (0..n).try_fold(0u32, |v, k| {
        Some((v << 4) | u32::from(hex_nib(*b.get(i + k)?)?))
    })
}

fn decode_escape(raw: &str, i: usize) -> Result<(char, usize), &'static str> {
    let b = raw.as_bytes();
    let ch = match *b.get(i).ok_or("unterminated escape")? {
        b'n' => '\n',
        b'r' => '\r',
        b't' => '\t',
        b'0' => '\0',
        b'\\' => '\\',
        b'"' => '"',
        b'\'' => '\'',
        b'x' => {
            return Ok((
                read_hex_n(b, i + 1, 2).ok_or("invalid \\xHH")? as u8 as char,
                i + 3,
            ));
        }
        b'u' if b.get(i + 1) == Some(&b'{') => {
            let rel = raw[i + 2..]
                .find('}')
                .filter(|&r| (1..=6).contains(&r))
                .ok_or("invalid \\u{...}")?;
            let v = read_hex_n(b, i + 2, rel).ok_or("invalid \\u{...}")?;
            return Ok((
                char::from_u32(v).ok_or("invalid Unicode scalar")?,
                i + 3 + rel,
            ));
        }
        b'u' => {
            let v = read_hex_n(b, i + 1, 4).ok_or("invalid \\uXXXX")?;
            return Ok((char::from_u32(v).ok_or("invalid surrogate")?, i + 5));
        }
        _ => return Err("invalid escape"),
    };
    Ok((ch, i + 1))
}

fn class_add_range(cc: &mut CharClass, lo: char, hi: char) {
    if lo <= '\u{7F}' {
        for b in (lo as u8)..=((hi as u32).min(0x7F) as u8) {
            cc.ascii[(b >> 6) as usize] |= 1u64 << (b & 63);
        }
    }
    if hi >= '\u{80}' {
        cc.ranges.push((lo.max('\u{80}'), hi));
    }
}

fn class_add_shorthand(cc: &mut CharClass, code: u8) {
    let [lo, hi] = match code | 0x20 {
        b'd' => [0x03FF_0000_0000_0000u64, 0],
        b's' => [0x0000_0001_0000_3E00, 0],
        b'w' => [0x03FF_0000_0000_0000, 0x07FF_FFFE_87FF_FFFE],
        _ => return,
    };
    if code == (code | 0x20) {
        cc.ascii[0] |= lo;
        cc.ascii[1] |= hi;
    } else {
        cc.ascii[0] |= !lo;
        cc.ascii[1] |= !hi;
        cc.ranges.push(('\u{80}', char::MAX));
    }
}

const fn grok_err_msg(err: &GrokError) -> &'static str {
    match err {
        GrokError::Unterminated(_) => "unterminated Grok",
        GrokError::UnknownFragment(_, _) => "unknown Grok fragment",
        GrokError::UnknownType(_, _) => "unknown Grok type",
        GrokError::InvalidCaptureName(_, _) => "invalid capture name",
        GrokError::Cycle(_) => "cyclic Grok fragment",
        GrokError::DepthExceeded => "Grok depth exceeded",
        GrokError::OutputLimitExceeded => "Grok size exceeded",
    }
}
