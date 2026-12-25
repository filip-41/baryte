//! Static CSS Selectors Level 4 compiler (combinators, namespaces, all 7 attribute operators +
//! `i`/`s` flags, structural & logical pseudo-classes `:is`/`:where`/`:not`/`:has`/`:nth-child(An+B
//! of S)`, form/content pseudo-classes, and `pup` display suffixes) lowering onto
//! [`crate::ir::nav::NavPlan`].

#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::ir::nav::{
    AttrCase, AttrOp, CssPseudo, DisplaySuffix, HasScope, NameTest, NavAxis, NavDialect, NavOp,
    NavPlan, NavPred, NodeTest,
};
use crate::lang::{CompileError, CompileErrorKind, DEFAULT_MAX_QUERY_DEPTH, hex_nib};

/// Compilation options for CSS Selectors Level 4 queries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CssOptions {
    /// Static `(prefix, namespace_uri)` bindings (`@namespace` equivalents).
    pub namespaces: Vec<(String, String)>,
    /// Optional default namespace URI for unprefixed type selectors.
    pub default_namespace: Option<String>,
    /// HTML ASCII case-insensitive element/attribute matching (defaults to `true`).
    pub html_mode: bool,
    /// Quirks mode (ASCII case-insensitive `.class` and `#id` matching).
    pub quirks_mode: bool,
    /// Maximum selector nesting depth (`:is`/`:not`/`:has`).
    pub max_depth: usize,
}

impl Default for CssOptions {
    #[inline]
    fn default() -> Self {
        Self {
            namespaces: Vec::new(),
            default_namespace: None,
            html_mode: true,
            quirks_mode: false,
            max_depth: DEFAULT_MAX_QUERY_DEPTH,
        }
    }
}

/// Compiles a CSS Selectors Level 4 string (with optional `pup` display suffix) using default options.
pub fn compile(src: &str) -> Result<NavPlan, CompileError> {
    compile_with_options(src, &CssOptions::default())
}

/// Compiles a CSS Selectors Level 4 string with explicit [`CssOptions`] into a [`NavPlan`].
pub fn compile_with_options(src: &str, opts: &CssOptions) -> Result<NavPlan, CompileError> {
    let (body, suffix) = split_display_suffix(src)?;
    let mut p = Parser {
        src: body,
        bytes: body.as_bytes(),
        pos: 0,
        opts,
        depth: 0,
    };
    p.skip_ws();
    if p.pos >= p.bytes.len() {
        return Err(p.syn("empty CSS selector"));
    }
    let list = p.parse_selector_list(false)?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err(p.syn("unexpected trailing token in CSS selector"));
    }
    let mut plan = if list.len() == 1 {
        compile_complex(&list[0], opts, true)
    } else {
        NavPlan::with_ops(
            NavDialect::Css,
            vec![NavOp::Union(
                list.iter()
                    .map(|c| compile_complex(c, opts, true))
                    .collect(),
            )],
        )
    };
    plan.display_suffix = suffix;
    plan.html_mode = opts.html_mode;
    plan.quirks_mode = opts.quirks_mode;
    Ok(plan)
}

fn split_display_suffix(src: &str) -> Result<(&str, DisplaySuffix), CompileError> {
    let trimmed = src.trim_end();
    let Some(open) = trimmed.ends_with('}').then(|| trimmed.rfind('{')).flatten() else {
        return Ok((trimmed, DisplaySuffix::Default));
    };
    let (inner, before) = (
        trimmed[open + 1..trimmed.len() - 1].trim(),
        &trimmed[..open],
    );
    let kw_start = before
        .char_indices()
        .rfind(|&(_, c)| !c.is_ascii_alphanumeric() && c != '-' && c != '_')
        .map_or(0, |(i, c)| i + c.len_utf8());
    let prefix = before[..kw_start].trim_end();
    if kw_start > 0 && before[..kw_start].len() == prefix.len() {
        return Ok((trimmed, DisplaySuffix::Default));
    }
    let suffix = match &before[kw_start..] {
        "json" if inner.is_empty() => DisplaySuffix::Json,
        "text" if inner.is_empty() => DisplaySuffix::Text,
        "html" if inner.is_empty() => DisplaySuffix::Html,
        "attr" if !inner.is_empty() => DisplaySuffix::Attr(String::from(inner)),
        "json" | "text" | "html" | "attr" => {
            return Err(CompileError::new(
                open,
                CompileErrorKind::Syntax,
                "invalid display suffix",
            ));
        }
        _ => return Ok((trimmed, DisplaySuffix::Default)),
    };
    Ok((prefix, suffix))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Comb {
    Desc,
    Child,
    Next,
    Subseq,
}

#[derive(Debug, Clone)]
struct Compound {
    elem: NodeTest,
    preds: Vec<NavPred>,
}

#[derive(Debug, Clone)]
struct Complex {
    leading: Option<Comb>,
    first: Compound,
    rest: Vec<(Comb, Compound)>,
}

fn push_preds(ops: &mut Vec<NavOp>, preds: &[NavPred]) {
    for p in preds {
        ops.push(if let NavPred::RelativeHas { scope, sub } = p {
            NavOp::RelativeHas {
                scope: *scope,
                sub: sub.clone(),
            }
        } else {
            NavOp::Filter(p.clone())
        });
    }
}

fn compile_complex(c: &Complex, opts: &CssOptions, rooted: bool) -> NavPlan {
    let mut ops = if rooted {
        vec![
            NavOp::Root,
            NavOp::Step {
                axis: NavAxis::Descendant,
                test: c.first.elem.clone(),
            },
        ]
    } else {
        vec![NavOp::Step {
            axis: NavAxis::SelfNode,
            test: c.first.elem.clone(),
        }]
    };
    push_preds(&mut ops, &c.first.preds);
    for (comb, comp) in &c.rest {
        ops.push(match comb {
            Comb::Desc => NavOp::Step {
                axis: NavAxis::Descendant,
                test: comp.elem.clone(),
            },
            Comb::Child => NavOp::Step {
                axis: NavAxis::Child,
                test: comp.elem.clone(),
            },
            Comb::Next => NavOp::NextElemSibling(comp.elem.clone()),
            Comb::Subseq => NavOp::Step {
                axis: NavAxis::FollowingSibling,
                test: comp.elem.clone(),
            },
        });
        push_preds(&mut ops, &comp.preds);
    }
    let mut plan = NavPlan::with_ops(NavDialect::Css, ops);
    plan.html_mode = opts.html_mode;
    plan.quirks_mode = opts.quirks_mode;
    plan
}

fn compound_to_pred(c: &Compound) -> NavPred {
    c.preds
        .iter()
        .fold(NavPred::NodeTest(c.elem.clone()), |acc, p| {
            NavPred::And(Box::new(acc), Box::new(p.clone()))
        })
}

fn complex_to_pred(c: &Complex, opts: &CssOptions) -> NavPred {
    if c.rest.is_empty() {
        return compound_to_pred(&c.first);
    }
    let mut chain = vec![&c.first];
    let mut combs = Vec::with_capacity(c.rest.len());
    for (cb, cp) in &c.rest {
        combs.push(*cb);
        chain.push(cp);
    }
    let subject = compound_to_pred(chain.pop().unwrap());
    let mut rev_ops = Vec::new();
    for (cb, cp) in combs.into_iter().rev().zip(chain.into_iter().rev()) {
        match cb {
            Comb::Child => rev_ops.push(NavOp::Step {
                axis: NavAxis::Parent,
                test: cp.elem.clone(),
            }),
            Comb::Desc => rev_ops.push(NavOp::Step {
                axis: NavAxis::Ancestor,
                test: cp.elem.clone(),
            }),
            Comb::Subseq => rev_ops.push(NavOp::Step {
                axis: NavAxis::PrecedingSibling,
                test: cp.elem.clone(),
            }),
            Comb::Next => {
                rev_ops.push(NavOp::StepFiltered {
                    axis: NavAxis::PrecedingSibling,
                    test: NodeTest::Any,
                    preds: vec![NavPred::Int(1)],
                });
                rev_ops.push(NavOp::Filter(NavPred::NodeTest(cp.elem.clone())));
            }
        }
        push_preds(&mut rev_ops, &cp.preds);
    }
    let mut rev_plan = NavPlan::with_ops(NavDialect::Css, rev_ops);
    rev_plan.html_mode = opts.html_mode;
    rev_plan.quirks_mode = opts.quirks_mode;
    NavPred::And(
        Box::new(subject),
        Box::new(NavPred::Query {
            plan: rev_plan,
            singular: false,
        }),
    )
}

fn list_to_pred(list: &[Complex], opts: &CssOptions) -> NavPred {
    list.iter()
        .map(|c| complex_to_pred(c, opts))
        .reduce(|a, b| NavPred::Or(Box::new(a), Box::new(b)))
        .unwrap_or(NavPred::Bool(false))
}

struct Parser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    opts: &'a CssOptions,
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

    fn skip_ws(&mut self) -> bool {
        let start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n' | 0x0C) {
                self.pos += 1;
            } else if b == b'/' && self.bytes.get(self.pos + 1) == Some(&b'*') {
                self.pos += 2;
                while self.pos + 1 < self.bytes.len()
                    && !(self.bytes[self.pos] == b'*' && self.bytes[self.pos + 1] == b'/')
                {
                    self.pos += 1;
                }
                self.pos = (self.pos + 2).min(self.bytes.len());
            } else {
                break;
            }
        }
        self.pos > start
    }

    fn parse_selector_list(&mut self, rel: bool) -> Result<Vec<Complex>, CompileError> {
        self.depth += 1;
        if self.depth > self.opts.max_depth {
            return Err(CompileError::new(
                self.pos,
                CompileErrorKind::Depth,
                "CSS max depth",
            ));
        }
        let mut list = Vec::new();
        loop {
            self.skip_ws();
            list.push(self.parse_complex(rel)?);
            self.skip_ws();
            if self.peek() == Some(b',') {
                self.pos += 1;
            } else {
                break;
            }
        }
        self.depth -= 1;
        Ok(list)
    }

    fn take_comb(&mut self) -> Option<Comb> {
        let c = match self.peek() {
            Some(b'>') => Comb::Child,
            Some(b'+') => Comb::Next,
            Some(b'~') => Comb::Subseq,
            _ => return None,
        };
        self.pos += 1;
        self.skip_ws();
        Some(c)
    }

    fn parse_complex(&mut self, rel: bool) -> Result<Complex, CompileError> {
        let leading = if rel { self.take_comb() } else { None };
        let first = self.parse_compound()?;
        let mut rest = Vec::new();
        loop {
            let ws = self.skip_ws();
            let comb = if let Some(c) = self.take_comb() {
                Some(c)
            } else if ws && !matches!(self.peek(), None | Some(b',' | b')')) {
                Some(Comb::Desc)
            } else {
                None
            };
            let Some(cb) = comb else {
                break;
            };
            rest.push((cb, self.parse_compound()?));
        }
        Ok(Complex {
            leading,
            first,
            rest,
        })
    }

    fn parse_compound(&mut self) -> Result<Compound, CompileError> {
        let mut elem = if matches!(self.peek(), Some(b'*' | b'|' | b'\\' | b'_' | b'-'))
            || self
                .peek()
                .is_some_and(|b| b.is_ascii_alphabetic() || b >= 0x80)
        {
            let (ns_uri, ns_any, local) = self.parse_qname(true)?;
            let fold = self.opts.html_mode && (ns_any || ns_uri.is_none());
            Some(NodeTest::element(ns_uri, ns_any, local, fold))
        } else {
            None
        };
        let mut preds = Vec::new();
        while let Some(c) = self.peek() {
            match c {
                b'.' => {
                    self.pos += 1;
                    preds.push(NavPred::Class(self.parse_ident()?));
                }
                b'#' => {
                    self.pos += 1;
                    preds.push(NavPred::Id(self.parse_ident()?));
                }
                b'[' => preds.push(self.parse_attr()?),
                b':' => {
                    self.pos += 1;
                    if self.peek() == Some(b':') {
                        return Err(self.syn("pseudo-elements not supported"));
                    }
                    preds.push(self.parse_pseudo()?);
                }
                _ => break,
            }
        }
        if elem.is_none() && preds.is_empty() {
            return Err(self.syn("expected CSS selector"));
        }
        let elem = elem
            .take()
            .unwrap_or_else(|| match &self.opts.default_namespace {
                Some(u) => NodeTest::element(Some(u.clone()), false, None, false),
                None => NodeTest::element(None, true, None, false),
            });
        Ok(Compound { elem, preds })
    }

    fn parse_qname(
        &mut self,
        is_elem: bool,
    ) -> Result<(Option<String>, bool, Option<String>), CompileError> {
        let local_or_star = |p: &mut Self| -> Result<Option<String>, CompileError> {
            if is_elem && p.peek() == Some(b'*') {
                p.pos += 1;
                Ok(None)
            } else {
                Ok(Some(p.parse_ident()?))
            }
        };
        if self.peek() == Some(b'|') {
            self.pos += 1;
            return Ok((None, false, local_or_star(self)?));
        }
        if self.peek() == Some(b'*') {
            self.pos += 1;
            if self.peek() == Some(b'|') {
                self.pos += 1;
                return Ok((None, true, local_or_star(self)?));
            }
            if !is_elem {
                return Err(self.syn("'*' invalid as attribute name"));
            }
            return Ok(match &self.opts.default_namespace {
                Some(u) => (Some(u.clone()), false, None),
                None => (None, true, None),
            });
        }
        let first = self.parse_ident()?;
        if self.peek() == Some(b'|') && self.bytes.get(self.pos + 1) != Some(&b'=') {
            self.pos += 1;
            let uri = self
                .opts
                .namespaces
                .iter()
                .find(|(p, _)| *p == first)
                .map(|(_, u)| u.clone())
                .ok_or_else(|| {
                    CompileError::new(
                        self.pos,
                        CompileErrorKind::Semantic,
                        "undeclared CSS namespace",
                    )
                })?;
            return Ok((Some(uri), false, local_or_star(self)?));
        }
        Ok(if is_elem {
            match &self.opts.default_namespace {
                Some(u) => (Some(u.clone()), false, Some(first)),
                None => (None, true, Some(first)),
            }
        } else {
            (None, false, Some(first))
        })
    }

    fn parse_attr(&mut self) -> Result<NavPred, CompileError> {
        self.pos += 1;
        self.skip_ws();
        let (ns_uri, ns_any, local) = self.parse_qname(false)?;
        let name_str = local.ok_or_else(|| self.syn("expected attribute name"))?;
        self.skip_ws();
        let (op, value, case) = if self.peek() == Some(b']') {
            (AttrOp::Exists, String::new(), AttrCase::HtmlAuto)
        } else {
            let op = match (self.peek(), self.bytes.get(self.pos + 1).copied()) {
                (Some(b'='), _) => {
                    self.pos += 1;
                    AttrOp::Eq
                }
                (Some(b'~'), Some(b'=')) => {
                    self.pos += 2;
                    AttrOp::Includes
                }
                (Some(b'|'), Some(b'=')) => {
                    self.pos += 2;
                    AttrOp::DashMatch
                }
                (Some(b'^'), Some(b'=')) => {
                    self.pos += 2;
                    AttrOp::Prefix
                }
                (Some(b'$'), Some(b'=')) => {
                    self.pos += 2;
                    AttrOp::Suffix
                }
                (Some(b'*'), Some(b'=')) => {
                    self.pos += 2;
                    AttrOp::Substring
                }
                _ => return Err(self.syn("expected attribute operator or ']'")),
            };
            self.skip_ws();
            let val = if matches!(self.peek(), Some(b'"' | b'\'')) {
                self.parse_str()?
            } else {
                self.parse_ident()?
            };
            self.skip_ws();
            let case = match self.peek() {
                Some(b'i' | b'I') => {
                    self.pos += 1;
                    self.skip_ws();
                    AttrCase::Insensitive
                }
                Some(b's' | b'S') => {
                    self.pos += 1;
                    self.skip_ws();
                    AttrCase::Sensitive
                }
                _ => AttrCase::HtmlAuto,
            };
            (op, val, case)
        };
        if self.peek() != Some(b']') {
            return Err(self.syn("expected ']'"));
        }
        self.pos += 1;
        let fold = self.opts.html_mode && !ns_any && ns_uri.is_none();
        Ok(NavPred::AttrMatch {
            name: NameTest::new(ns_uri, ns_any, Some(name_str), fold),
            op,
            value,
            case,
        })
    }

    fn parse_pseudo(&mut self) -> Result<NavPred, CompileError> {
        let off = self.pos;
        let lower = self.parse_ident()?.to_ascii_lowercase();
        if self.peek() != Some(b'(') {
            return Ok(NavPred::CssPseudo(match lower.as_str() {
                "root" => CssPseudo::Root,
                "empty" => CssPseudo::Empty,
                "first-child" => CssPseudo::FirstChild,
                "last-child" => CssPseudo::LastChild,
                "only-child" => CssPseudo::OnlyChild,
                "first-of-type" => CssPseudo::FirstOfType,
                "last-of-type" => CssPseudo::LastOfType,
                "only-of-type" => CssPseudo::OnlyOfType,
                "checked" => CssPseudo::Checked,
                "disabled" => CssPseudo::Disabled,
                "enabled" => CssPseudo::Enabled,
                _ => {
                    return Err(CompileError::new(
                        off,
                        CompileErrorKind::Syntax,
                        "unknown CSS pseudo-class",
                    ));
                }
            }));
        }
        self.pos += 1;
        self.skip_ws();
        let pred = match lower.as_str() {
            "is" | "where" => list_to_pred(&self.parse_selector_list(false)?, self.opts),
            "not" => NavPred::Not(Box::new(list_to_pred(
                &self.parse_selector_list(false)?,
                self.opts,
            ))),
            "has" => self
                .parse_selector_list(true)?
                .iter()
                .map(|c| NavPred::RelativeHas {
                    scope: match c.leading {
                        Some(Comb::Child) => HasScope::Child,
                        Some(Comb::Next) => HasScope::NextSibling,
                        Some(Comb::Subseq) => HasScope::SubsequentSibling,
                        _ => HasScope::Descendant,
                    },
                    sub: compile_complex(c, self.opts, false),
                })
                .reduce(|a, b| NavPred::Or(Box::new(a), Box::new(b)))
                .unwrap_or(NavPred::Bool(false)),
            "nth-child" | "nth-last-child" => {
                let (a, b) = self.parse_an_plus_b()?;
                self.skip_ws();
                let of_filter = if self.peek_word_ci(b"of") {
                    self.pos += 2;
                    self.skip_ws();
                    Some(Box::new(list_to_pred(
                        &self.parse_selector_list(false)?,
                        self.opts,
                    )))
                } else {
                    None
                };
                NavPred::CssPseudo(CssPseudo::NthChild {
                    a,
                    b,
                    from_end: lower == "nth-last-child",
                    of_filter,
                })
            }
            "nth-of-type" | "nth-last-of-type" => {
                let (a, b) = self.parse_an_plus_b()?;
                NavPred::CssPseudo(CssPseudo::NthOfType {
                    a,
                    b,
                    from_end: lower == "nth-last-of-type",
                })
            }
            "contains" => {
                let text = if matches!(self.peek(), Some(b'"' | b'\'')) {
                    self.parse_str()?
                } else {
                    let s0 = self.pos;
                    while self.pos < self.bytes.len() && self.bytes[self.pos] != b')' {
                        self.pos += 1;
                    }
                    String::from(self.src[s0..self.pos].trim())
                };
                NavPred::CssPseudo(CssPseudo::Contains(text))
            }
            _ => {
                return Err(CompileError::new(
                    off,
                    CompileErrorKind::Syntax,
                    "unknown functional pseudo-class",
                ));
            }
        };
        self.skip_ws();
        if self.peek() != Some(b')') {
            return Err(self.syn("expected ')'"));
        }
        self.pos += 1;
        Ok(pred)
    }

    fn peek_word_ci(&self, kw: &[u8]) -> bool {
        let rest = &self.bytes[self.pos..];
        rest.len() >= kw.len()
            && rest[..kw.len()].eq_ignore_ascii_case(kw)
            && !rest
                .get(kw.len())
                .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'-' || *b == b'_')
    }

    fn parse_uint_i32(&mut self) -> Result<Option<i32>, CompileError> {
        let (d0, mut num) = (self.pos, 0i32);
        while let Some(b) = self.peek().filter(u8::is_ascii_digit) {
            num = num
                .checked_mul(10)
                .and_then(|v| v.checked_add(i32::from(b - b'0')))
                .ok_or_else(|| self.syn("An+B overflow"))?;
            self.pos += 1;
        }
        Ok((self.pos > d0).then_some(num))
    }

    fn parse_an_plus_b(&mut self) -> Result<(i32, i32), CompileError> {
        self.skip_ws();
        if self.peek_word_ci(b"odd") {
            self.pos += 3;
            return Ok((2, 1));
        }
        if self.peek_word_ci(b"even") {
            self.pos += 4;
            return Ok((2, 0));
        }
        let sign = match self.peek() {
            Some(b'+') => {
                self.pos += 1;
                1
            }
            Some(b'-') => {
                self.pos += 1;
                -1
            }
            _ => 1,
        };
        let num = self.parse_uint_i32()?;
        if matches!(self.peek(), Some(b'n' | b'N')) {
            self.pos += 1;
            let a = sign * num.unwrap_or(1);
            self.skip_ws();
            let b_sign = match self.peek() {
                Some(b'+') => {
                    self.pos += 1;
                    1
                }
                Some(b'-') => {
                    self.pos += 1;
                    -1
                }
                _ => return Ok((a, 0)),
            };
            self.skip_ws();
            let b = self
                .parse_uint_i32()?
                .ok_or_else(|| self.syn("expected integer in An+B"))?;
            Ok((a, b_sign * b))
        } else {
            num.map(|v| (0, sign * v))
                .ok_or_else(|| self.syn("invalid An+B"))
        }
    }

    fn parse_ident(&mut self) -> Result<String, CompileError> {
        let mut out = String::new();
        while let Some(b) = self.peek() {
            if b == b'\\' {
                out.push(self.parse_escape()?);
            } else if b.is_ascii_alphanumeric() || b == b'-' || b == b'_' {
                out.push(b as char);
                self.pos += 1;
            } else if b >= 0x80 {
                let ch = self.src[self.pos..].chars().next().unwrap();
                out.push(ch);
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
        if out.is_empty() {
            Err(self.syn("expected CSS identifier"))
        } else {
            Ok(out)
        }
    }

    fn parse_str(&mut self) -> Result<String, CompileError> {
        let q = self.peek().ok_or_else(|| self.syn("expected string"))?;
        self.pos += 1;
        let mut out = String::new();
        while let Some(b) = self.peek() {
            if b == q {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                out.push(self.parse_escape()?);
                continue;
            }
            let ch = self.src[self.pos..].chars().next().unwrap();
            out.push(ch);
            self.pos += ch.len_utf8();
        }
        Err(self.syn("unterminated CSS string"))
    }

    fn parse_escape(&mut self) -> Result<char, CompileError> {
        self.pos += 1;
        let b = self.peek().ok_or_else(|| self.syn("unterminated escape"))?;
        if b.is_ascii_hexdigit() {
            let (mut val, mut cnt) = (0u32, 0);
            while cnt < 6
                && let Some(d) = self.peek().and_then(hex_nib)
            {
                self.pos += 1;
                val = (val << 4) | u32::from(d);
                cnt += 1;
            }
            if matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n' | 0x0C)) {
                self.pos +=
                    if self.peek() == Some(b'\r') && self.bytes.get(self.pos + 1) == Some(&b'\n') {
                        2
                    } else {
                        1
                    };
            }
            Ok(char::from_u32(val)
                .filter(|&c| c != '\0')
                .unwrap_or('\u{FFFD}'))
        } else {
            let ch = self.src[self.pos..].chars().next().unwrap();
            self.pos += ch.len_utf8();
            Ok(ch)
        }
    }
}
