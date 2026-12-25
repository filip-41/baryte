//! XPath 1.0 expression, predicate, existential comparison, and §4 function evaluators.

#![forbid(unsafe_code)]

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::ir::nav::{NavArithOp, NavCmpOp, NavPred, XPathFunc};
use crate::model::NodeKind;
use crate::model::facts::NamespaceTable;

use super::super::NavError;
use super::super::eval::{EvalCtx, eval_plan_from, eval_relative_has_contains};
use super::super::index::{
    ElementView, TapeIndex, attr_ns_uri, elem_ns_uri, elem_tag_qname, is_vns,
};

#[inline]
fn is_exact_int_f64(x: f64) -> bool {
    x.is_nan() || x.is_infinite() || x == 0.0 || x.abs() >= 4_503_599_627_370_496.0
}

#[inline]
pub(crate) fn floor_f64(x: f64) -> f64 {
    if is_exact_int_f64(x) {
        return x;
    }
    let t = (x as i64) as f64;
    if t > x { t - 1.0 } else { t }
}

#[inline]
pub(crate) fn ceil_f64(x: f64) -> f64 {
    if is_exact_int_f64(x) {
        return x;
    }
    let t = (x as i64) as f64;
    if t < x {
        t + 1.0
    } else if t == 0.0 && x.is_sign_negative() {
        -0.0
    } else {
        t
    }
}

#[inline]
pub(crate) fn xpath_round_f64(x: f64) -> f64 {
    if is_exact_int_f64(x) {
        return x;
    }
    if (-0.5..0.0).contains(&x) {
        return -0.0;
    }
    let f = floor_f64(x);
    if x - f >= 0.5 { f + 1.0 } else { f }
}

#[inline]
fn is_xml_ws(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\r' | '\n')
}

pub(crate) fn parse_xpath_number(s: &str) -> f64 {
    let t = s.trim_matches(is_xml_ws);
    if t.is_empty() {
        return f64::NAN;
    }
    let bytes = t.as_bytes();
    let (mut i, mut digits, mut dot) = (usize::from(bytes[0] == b'-'), 0usize, false);
    while i < bytes.len() {
        match bytes[i] {
            b'0'..=b'9' => digits += 1,
            b'.' if !dot => dot = true,
            _ => return f64::NAN,
        }
        i += 1;
    }
    if digits == 0 {
        f64::NAN
    } else {
        t.parse::<f64>().unwrap_or(f64::NAN)
    }
}

pub(crate) fn format_xpath_number(n: f64) -> String {
    if n.is_nan() {
        String::from("NaN")
    } else if n == 0.0 {
        String::from("0")
    } else if n.is_infinite() {
        String::from(if n.is_sign_negative() {
            "-Infinity"
        } else {
            "Infinity"
        })
    } else if n.abs() < 9_007_199_254_740_992.0 && floor_f64(n) == n {
        format!("{}", n as i64)
    } else {
        format!("{n}")
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum XPathVal {
    NodeSet(Vec<u32>),
    Bool(bool),
    Num(f64),
    Str(String),
}

impl XPathVal {
    pub(crate) fn to_bool(&self) -> bool {
        match self {
            Self::NodeSet(ns) => !ns.is_empty(),
            Self::Bool(b) => *b,
            Self::Num(n) => *n != 0.0 && !n.is_nan(),
            Self::Str(s) => !s.is_empty(),
        }
    }
    pub(crate) fn to_string(&self, idx: &TapeIndex<'_, '_>) -> String {
        match self {
            Self::NodeSet(ns) => ns
                .first()
                .map(|&h| idx.xpath_string_value(h))
                .unwrap_or_default(),
            Self::Bool(b) => String::from(if *b { "true" } else { "false" }),
            Self::Num(n) => format_xpath_number(*n),
            Self::Str(s) => s.clone(),
        }
    }
    pub(crate) fn to_num(&self, idx: &TapeIndex<'_, '_>) -> f64 {
        match self {
            Self::NodeSet(_) => parse_xpath_number(&self.to_string(idx)),
            Self::Bool(b) => {
                if *b {
                    1.0
                } else {
                    0.0
                }
            }
            Self::Num(n) => *n,
            Self::Str(s) => parse_xpath_number(s),
        }
    }
}

pub(crate) fn eval_xpath_pred(
    ctx: &mut EvalCtx<'_, '_>,
    node: u32,
    pos: usize,
    last: usize,
    pred: &NavPred,
) -> Result<bool, NavError> {
    Ok(match eval_xpath_expr(ctx, node, pos, last, pred)? {
        XPathVal::Num(n) => n == (pos as f64),
        v => v.to_bool(),
    })
}

pub(crate) fn eval_xpath_expr(
    ctx: &mut EvalCtx<'_, '_>,
    node: u32,
    pos: usize,
    last: usize,
    expr: &NavPred,
) -> Result<XPathVal, NavError> {
    ctx.charge_step()?;
    match expr {
        NavPred::Bool(b) => Ok(XPathVal::Bool(*b)),
        NavPred::Number(n) => Ok(XPathVal::Num(*n)),
        NavPred::Int(i) => Ok(XPathVal::Num(*i as f64)),
        NavPred::String(s) => Ok(XPathVal::Str(s.clone())),
        NavPred::Null => Ok(XPathVal::Str(String::new())),
        NavPred::Not(e) => Ok(XPathVal::Bool(
            !eval_xpath_expr(ctx, node, pos, last, e)?.to_bool(),
        )),
        NavPred::And(l, r) => Ok(XPathVal::Bool(
            eval_xpath_expr(ctx, node, pos, last, l)?.to_bool()
                && eval_xpath_expr(ctx, node, pos, last, r)?.to_bool(),
        )),
        NavPred::Or(l, r) => Ok(XPathVal::Bool(
            eval_xpath_expr(ctx, node, pos, last, l)?.to_bool()
                || eval_xpath_expr(ctx, node, pos, last, r)?.to_bool(),
        )),
        NavPred::Neg(e) => Ok(XPathVal::Num(
            -eval_xpath_expr(ctx, node, pos, last, e)?.to_num(ctx.idx),
        )),
        NavPred::Arith(op, l, r) => {
            let (a, b) = (
                eval_xpath_expr(ctx, node, pos, last, l)?.to_num(ctx.idx),
                eval_xpath_expr(ctx, node, pos, last, r)?.to_num(ctx.idx),
            );
            Ok(XPathVal::Num(match op {
                NavArithOp::Add => a + b,
                NavArithOp::Sub => a - b,
                NavArithOp::Mul => a * b,
                NavArithOp::Div => a / b,
                NavArithOp::Mod => a % b,
            }))
        }
        NavPred::CmpXPath(op, l, r) => {
            let (lv, rv) = (
                eval_xpath_expr(ctx, node, pos, last, l)?,
                eval_xpath_expr(ctx, node, pos, last, r)?,
            );
            Ok(XPathVal::Bool(cmp_xpath(ctx, *op, &lv, &rv)?))
        }
        NavPred::AttrMatch {
            name,
            op,
            value,
            case,
        } => Ok(XPathVal::Bool(super::css::eval_attr_match(
            ctx.idx, node, name, *op, value, *case, false, false,
        ))),
        NavPred::Query { plan, .. } => Ok(XPathVal::NodeSet(eval_plan_from(ctx, &[node], plan)?)),
        NavPred::RelativeHas { scope, sub } => Ok(XPathVal::Bool(eval_relative_has_contains(
            ctx, *scope, sub, node,
        )?)),
        NavPred::XPathFunc(func, args) => eval_xpath_func(ctx, node, pos, last, *func, args),
        _ => Ok(XPathVal::Bool(false)),
    }
}

#[inline]
fn cmp_num(op: NavCmpOp, a: f64, b: f64) -> bool {
    match op {
        NavCmpOp::Eq => a == b,
        NavCmpOp::Ne => a != b,
        NavCmpOp::Lt => a < b,
        NavCmpOp::Le => a <= b,
        NavCmpOp::Gt => a > b,
        NavCmpOp::Ge => a >= b,
    }
}

#[inline]
fn flip_cmp(op: NavCmpOp) -> NavCmpOp {
    match op {
        NavCmpOp::Lt => NavCmpOp::Gt,
        NavCmpOp::Le => NavCmpOp::Ge,
        NavCmpOp::Gt => NavCmpOp::Lt,
        NavCmpOp::Ge => NavCmpOp::Le,
        other => other,
    }
}

fn cmp_xpath(
    ctx: &mut EvalCtx<'_, '_>,
    op: NavCmpOp,
    lhs: &XPathVal,
    rhs: &XPathVal,
) -> Result<bool, NavError> {
    let is_eq = matches!(op, NavCmpOp::Eq | NavCmpOp::Ne);
    match (lhs, rhs) {
        (XPathVal::NodeSet(ls), XPathVal::NodeSet(rs)) => {
            for &a in ls {
                let sa = ctx.idx.xpath_string_value(a);
                let na = if is_eq { 0.0 } else { parse_xpath_number(&sa) };
                for &b in rs {
                    ctx.charge_step()?;
                    let sb = ctx.idx.xpath_string_value(b);
                    let matched = if is_eq {
                        (sa == sb) == (op == NavCmpOp::Eq)
                    } else {
                        cmp_num(op, na, parse_xpath_number(&sb))
                    };
                    if matched {
                        return Ok(true);
                    }
                }
            }
            Ok(false)
        }
        (XPathVal::NodeSet(ls), XPathVal::Bool(rb)) => cmp_xpath(
            ctx,
            op,
            &XPathVal::Bool(!ls.is_empty()),
            &XPathVal::Bool(*rb),
        ),
        (XPathVal::NodeSet(ls), XPathVal::Num(rn)) => {
            for &a in ls {
                ctx.charge_step()?;
                if cmp_num(op, parse_xpath_number(&ctx.idx.xpath_string_value(a)), *rn) {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        (XPathVal::NodeSet(ls), XPathVal::Str(rs)) => {
            let rn = if is_eq { 0.0 } else { parse_xpath_number(rs) };
            for &a in ls {
                ctx.charge_step()?;
                let sa = ctx.idx.xpath_string_value(a);
                let matched = if is_eq {
                    (sa == *rs) == (op == NavCmpOp::Eq)
                } else {
                    cmp_num(op, parse_xpath_number(&sa), rn)
                };
                if matched {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        (_, XPathVal::NodeSet(_)) => cmp_xpath(ctx, flip_cmp(op), rhs, lhs),
        _ if !is_eq => Ok(cmp_num(op, lhs.to_num(ctx.idx), rhs.to_num(ctx.idx))),
        _ if matches!(lhs, XPathVal::Bool(_)) || matches!(rhs, XPathVal::Bool(_)) => {
            Ok((lhs.to_bool() == rhs.to_bool()) == (op == NavCmpOp::Eq))
        }
        _ if matches!(lhs, XPathVal::Num(_)) || matches!(rhs, XPathVal::Num(_)) => {
            Ok(cmp_num(op, lhs.to_num(ctx.idx), rhs.to_num(ctx.idx)))
        }
        _ => Ok((lhs.to_string(ctx.idx) == rhs.to_string(ctx.idx)) == (op == NavCmpOp::Eq)),
    }
}

fn eval_xpath_func(
    ctx: &mut EvalCtx<'_, '_>,
    node: u32,
    pos: usize,
    last: usize,
    func: XPathFunc,
    args: &[NavPred],
) -> Result<XPathVal, NavError> {
    let idx = ctx.idx;
    let mut arg = |i: usize| eval_xpath_expr(ctx, node, pos, last, &args[i]);
    let str_or_self = |ctx: &mut EvalCtx<'_, '_>| -> Result<String, NavError> {
        if args.is_empty() {
            Ok(idx.xpath_string_value(node))
        } else {
            Ok(eval_xpath_expr(ctx, node, pos, last, &args[0])?.to_string(idx))
        }
    };
    match func {
        XPathFunc::Last => Ok(XPathVal::Num(last as f64)),
        XPathFunc::Position => Ok(XPathVal::Num(pos as f64)),
        XPathFunc::True => Ok(XPathVal::Bool(true)),
        XPathFunc::False => Ok(XPathVal::Bool(false)),
        XPathFunc::Count => match arg(0)? {
            XPathVal::NodeSet(ns) => Ok(XPathVal::Num(ns.len() as f64)),
            _ => Err(NavError::TypeError("count() requires a node-set")),
        },
        XPathFunc::Id => {
            let mut ids: Vec<String> = Vec::new();
            let mut push_ids = |s: &str| {
                ids.extend(
                    s.split(is_xml_ws)
                        .filter(|t| !t.is_empty())
                        .map(String::from),
                );
            };
            match arg(0)? {
                XPathVal::NodeSet(ns) => {
                    for h in ns {
                        push_ids(&idx.xpath_string_value(h));
                    }
                }
                other => push_ids(&other.to_string(idx)),
            }
            let mut out = Vec::new();
            if !ids.is_empty() {
                for (i, n) in idx.tape().nodes().iter().enumerate() {
                    ctx.charge_step()?;
                    if n.kind() != Some(NodeKind::Element) {
                        continue;
                    }
                    let v = idx.element_view(i as u32);
                    let matches_id = |attr: &[u8]| {
                        v.attr_value(attr, false)
                            .is_some_and(|val| ids.iter().any(|w| w.as_bytes() == val))
                    };
                    if matches_id(b"id") || matches_id(b"xml:id") {
                        out.push(i as u32);
                    }
                }
            }
            Ok(XPathVal::NodeSet(out))
        }
        XPathFunc::LocalName | XPathFunc::NamespaceUri | XPathFunc::Name => {
            let target = if args.is_empty() {
                Some(node)
            } else {
                match arg(0)? {
                    XPathVal::NodeSet(ns) => ns.first().copied(),
                    _ => return Err(NavError::TypeError("name function requires a node-set")),
                }
            };
            Ok(XPathVal::Str(target.map_or_else(String::new, |h| {
                xpath_node_name_part(idx, h, func)
            })))
        }
        XPathFunc::String => Ok(XPathVal::Str(str_or_self(ctx)?)),
        XPathFunc::Concat => {
            let mut out = String::new();
            for i in 0..args.len() {
                out.push_str(&arg(i)?.to_string(idx));
            }
            Ok(XPathVal::Str(out))
        }
        XPathFunc::StartsWith => Ok(XPathVal::Bool(
            arg(0)?
                .to_string(idx)
                .starts_with(arg(1)?.to_string(idx).as_str()),
        )),
        XPathFunc::Contains => Ok(XPathVal::Bool(
            arg(0)?
                .to_string(idx)
                .contains(arg(1)?.to_string(idx).as_str()),
        )),
        XPathFunc::SubstringBefore => {
            let (a, b) = (arg(0)?.to_string(idx), arg(1)?.to_string(idx));
            Ok(XPathVal::Str(
                a.find(b.as_str())
                    .map(|p| String::from(&a[..p]))
                    .unwrap_or_default(),
            ))
        }
        XPathFunc::SubstringAfter => {
            let (a, b) = (arg(0)?.to_string(idx), arg(1)?.to_string(idx));
            Ok(XPathVal::Str(
                a.find(b.as_str())
                    .map(|p| String::from(&a[p + b.len()..]))
                    .unwrap_or_default(),
            ))
        }
        XPathFunc::Substring => {
            let s = arg(0)?.to_string(idx);
            let start = xpath_round_f64(arg(1)?.to_num(idx));
            let end = if args.len() >= 3 {
                Some(start + xpath_round_f64(arg(2)?.to_num(idx)))
            } else {
                None
            };
            let out: String = s
                .chars()
                .enumerate()
                .filter_map(|(i, ch)| {
                    let p = (i + 1) as f64;
                    (p >= start && end.is_none_or(|e| p < e)).then_some(ch)
                })
                .collect();
            Ok(XPathVal::Str(out))
        }
        XPathFunc::StringLength => Ok(XPathVal::Num(str_or_self(ctx)?.chars().count() as f64)),
        XPathFunc::NormalizeSpace => {
            let s = str_or_self(ctx)?;
            let mut out = String::new();
            for tok in s.split(is_xml_ws).filter(|t| !t.is_empty()) {
                if !out.is_empty() {
                    out.push(' ');
                }
                out.push_str(tok);
            }
            Ok(XPathVal::Str(out))
        }
        XPathFunc::Translate => {
            let (s, from, to): (String, Vec<char>, Vec<char>) = (
                arg(0)?.to_string(idx),
                arg(1)?.to_string(idx).chars().collect(),
                arg(2)?.to_string(idx).chars().collect(),
            );
            let out = s
                .chars()
                .filter_map(|c| match from.iter().position(|&f| f == c) {
                    Some(i) => to.get(i).copied(),
                    None => Some(c),
                })
                .collect();
            Ok(XPathVal::Str(out))
        }
        XPathFunc::Boolean => Ok(XPathVal::Bool(arg(0)?.to_bool())),
        XPathFunc::Not => Ok(XPathVal::Bool(!arg(0)?.to_bool())),
        XPathFunc::Lang => {
            let want = arg(0)?.to_string(idx);
            let mut cur = Some(node);
            while let Some(c) = cur {
                if !is_vns(c)
                    && idx.tape().nodes().get(c as usize).and_then(|n| n.kind())
                        == Some(NodeKind::Element)
                    && let Some(val) = idx.element_view(c).attr_value(b"xml:lang", false)
                {
                    let wb = want.as_bytes();
                    return Ok(XPathVal::Bool(
                        val.eq_ignore_ascii_case(wb)
                            || (val.len() > wb.len()
                                && val[wb.len()] == b'-'
                                && val[..wb.len()].eq_ignore_ascii_case(wb)),
                    ));
                }
                cur = idx.parent_of(c);
            }
            Ok(XPathVal::Bool(false))
        }
        XPathFunc::Number => Ok(XPathVal::Num(if args.is_empty() {
            parse_xpath_number(&idx.xpath_string_value(node))
        } else {
            arg(0)?.to_num(idx)
        })),
        XPathFunc::Sum => match arg(0)? {
            XPathVal::NodeSet(ns) => Ok(XPathVal::Num(
                ns.into_iter()
                    .map(|h| parse_xpath_number(&idx.xpath_string_value(h)))
                    .sum(),
            )),
            _ => Err(NavError::TypeError("sum() requires a node-set")),
        },
        XPathFunc::Floor => Ok(XPathVal::Num(floor_f64(arg(0)?.to_num(idx)))),
        XPathFunc::Ceiling => Ok(XPathVal::Num(ceil_f64(arg(0)?.to_num(idx)))),
        XPathFunc::Round => Ok(XPathVal::Num(xpath_round_f64(arg(0)?.to_num(idx)))),
    }
}

fn xpath_node_name_part(idx: &TapeIndex<'_, '_>, handle: u32, func: XPathFunc) -> String {
    if is_vns(handle) {
        return match func {
            XPathFunc::LocalName | XPathFunc::Name => idx
                .vns_prefix_bytes(handle)
                .map(|b| String::from_utf8_lossy(b).into_owned())
                .unwrap_or_default(),
            _ => String::new(),
        };
    }
    let tape = idx.tape();
    let Some(&n) = tape.nodes().get(handle as usize) else {
        return String::new();
    };
    let prev_bytes = || {
        handle
            .checked_sub(1)
            .and_then(|k| tape.nodes().get(k as usize))
            .and_then(|&kn| tape.raw_bytes(kn))
            .unwrap_or(b"")
    };
    let slice = match (n.kind(), func) {
        (Some(NodeKind::Element), XPathFunc::Name) => elem_tag_qname(tape, handle),
        (Some(NodeKind::Element), XPathFunc::LocalName) => {
            NamespaceTable::split_qname(elem_tag_qname(tape, handle)).1
        }
        (Some(NodeKind::Element), XPathFunc::NamespaceUri) => elem_ns_uri(tape, handle),
        (Some(NodeKind::Attr), XPathFunc::Name) => prev_bytes(),
        (Some(NodeKind::Attr), XPathFunc::LocalName) => NamespaceTable::split_qname(prev_bytes()).1,
        (Some(NodeKind::Attr), XPathFunc::NamespaceUri) => {
            attr_ns_uri(tape, idx.parent_of(handle).unwrap_or(0), handle)
        }
        (Some(NodeKind::Pi), XPathFunc::Name | XPathFunc::LocalName) => prev_bytes(),
        _ => b"",
    };
    String::from_utf8_lossy(slice).into_owned()
}
