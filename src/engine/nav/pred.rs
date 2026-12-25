//! Predicate and expression evaluators for XPath 1.0 (existential comparisons and 27 §4
//! functions), RFC 9535 JSONPath (strict value semantics `Nothing != null` and 5 §2.4 functions),
//! and CSS Selectors Level 4 attribute/pseudo-class matchers.

#![forbid(unsafe_code)]

use alloc::borrow::Cow;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::ir::nav::{
    AttrCase, AttrOp, CssPseudo, JsonPathFunc, NameTest, NavArithOp, NavAxis, NavCmpOp, NavPred,
    NodeTest, XPathFunc,
};
use crate::model::facts::NamespaceTable;
use crate::model::{Node, NodeKind, NodeRole, TreeTape, node_flags};

use super::NavError;
use super::eval::{EvalCtx, eval_plan_from, eval_relative_has_contains};
use super::index::{
    ElementView, TapeIndex, attr_ns_uri, decode_node_str, elem_ns_uri, elem_tag_qname, is_vns,
};
use super::iregexp::IRegexp;

const MAX_IREGEXP_CACHE: usize = 256;

/// HTML Living Standard §4.16.3: 46 HTML attribute names matching ASCII case-insensitively.
const HTML_CI_ATTRS_PACKED: &[u8] = b"|accept|accept-charset|align|alink|axis|bgcolor|charset|checked|clear|codetype|color|compact|declare|defer|dir|direction|disabled|enctype|face|frame|hreflang|http-equiv|lang|language|link|media|method|multiple|nohref|noresize|noshade|nowrap|readonly|rel|rev|rules|scope|scrolling|selected|shape|target|text|type|valign|valuetype|vlink|";

#[inline(always)]
const fn html_ci_hash6(s: &[u8], start: usize, end: usize) -> u32 {
    let len = end - start;
    if len == 0 {
        return 0;
    }
    let (a, b) = ((s[start] | 0x20) as u32, (s[end - 1] | 0x20) as u32);
    (a.wrapping_mul(31) ^ b.wrapping_mul(17) ^ (len as u32).wrapping_mul(7)) & 63
}

const HTML_CI_ATTR_MASK: u64 = {
    let (mut mask, mut i) = (0u64, 1usize);
    while i < HTML_CI_ATTRS_PACKED.len() {
        let start = i;
        while i < HTML_CI_ATTRS_PACKED.len() && HTML_CI_ATTRS_PACKED[i] != b'|' {
            i += 1;
        }
        if i > start {
            mask |= 1u64 << html_ci_hash6(HTML_CI_ATTRS_PACKED, start, i);
        }
        i += 1;
    }
    mask
};

#[inline]
pub(crate) fn is_html_ci_attr(name: &[u8]) -> bool {
    if !(3..=14).contains(&name.len())
        || (HTML_CI_ATTR_MASK & (1u64 << html_ci_hash6(name, 0, name.len()))) == 0
    {
        return false;
    }
    let mut pat = [b'|'; 16];
    for (dst, &b) in pat[1..=name.len()].iter_mut().zip(name) {
        *dst = b.to_ascii_lowercase();
    }
    let needle = &pat[..name.len() + 2];
    HTML_CI_ATTRS_PACKED
        .windows(needle.len())
        .any(|w| w == needle)
}

#[inline]
fn match_name_test(node: Node, qname: &[u8], got_uri: &[u8], nt: &NameTest) -> bool {
    if nt.hash16 != 0 {
        let nh = node.name_hash16();
        if nh != 0 && nh != nt.hash16 {
            return false;
        }
    }
    if let Some(want) = &nt.local {
        let (_, local) = NamespaceTable::split_qname(qname);
        let ok = if nt.ascii_ci {
            local.eq_ignore_ascii_case(want.as_bytes())
        } else {
            local == want.as_bytes()
        };
        if !ok {
            return false;
        }
    }
    nt.ns_any
        || match &nt.ns_uri {
            None => got_uri.is_empty(),
            Some(u) => got_uri == u.as_bytes(),
        }
}

/// Evaluates whether `handle` satisfies `test` on `axis`.
#[inline]
pub(crate) fn matches_node_test(
    idx: &TapeIndex<'_, '_>,
    handle: u32,
    axis: NavAxis,
    test: &NodeTest,
) -> bool {
    let tape = idx.tape();
    let nodes = tape.nodes();
    if is_vns(handle) {
        return match test {
            NodeTest::Node => true,
            NodeTest::Any => axis == NavAxis::Namespace,
            NodeTest::Namespace(None) => true,
            NodeTest::Namespace(Some(p)) => idx
                .vns_prefix_bytes(handle)
                .is_some_and(|b| b == p.as_bytes()),
            _ => false,
        };
    }
    let Some(&node) = nodes.get(handle as usize) else {
        return false;
    };
    let Some(kind) = node.kind() else {
        return false;
    };
    match test {
        NodeTest::Any => match axis {
            NavAxis::Attribute => kind == NodeKind::Attr,
            NavAxis::Namespace => false,
            _ => {
                kind == NodeKind::Element
                    || (!kind.is_markup() && node.role() == Some(NodeRole::Value))
            }
        },
        NodeTest::Node => kind != NodeKind::Doctype && node.role() == Some(NodeRole::Value),
        NodeTest::Text => kind == NodeKind::Text,
        NodeTest::Comment => kind == NodeKind::Comment,
        NodeTest::Pi(target) => {
            kind == NodeKind::Pi
                && match target {
                    None => true,
                    Some(w) => {
                        handle > 0
                            && nodes
                                .get((handle - 1) as usize)
                                .and_then(|&k| tape.raw_bytes(k))
                                == Some(w.as_bytes())
                    }
                }
        }
        NodeTest::Element(nt) => {
            kind == NodeKind::Element
                && match_name_test(
                    node,
                    elem_tag_qname(tape, handle),
                    elem_ns_uri(tape, handle),
                    nt,
                )
        }
        NodeTest::Attr(nt) => {
            if kind != NodeKind::Attr {
                return false;
            }
            let qname = handle
                .checked_sub(1)
                .and_then(|k| nodes.get(k as usize))
                .and_then(|&n| tape.raw_bytes(n))
                .unwrap_or(b"");
            let owner = idx.parent_of(handle).unwrap_or(0);
            match_name_test(node, qname, attr_ns_uri(tape, owner, handle), nt)
        }
        NodeTest::Namespace(_)
        | NodeTest::Key { .. }
        | NodeTest::Index(_)
        | NodeTest::Slice { .. } => false,
    }
}

fn eval_class_match(
    idx: &TapeIndex<'_, '_>,
    handle: u32,
    cls: &str,
    html_mode: bool,
    quirks: bool,
) -> bool {
    if cls.is_empty() || is_vns(handle) {
        return false;
    }
    let view = idx.element_view(handle);
    let ascii_ci = html_mode || view.is_html_ns();
    view.attr_value(b"class", ascii_ci).is_some_and(|val| {
        val.split(|&b| matches!(b, b' ' | b'\t' | b'\r' | b'\n' | 0x0C))
            .any(|t| {
                if quirks {
                    t.eq_ignore_ascii_case(cls.as_bytes())
                } else {
                    t == cls.as_bytes()
                }
            })
    })
}

fn eval_id_match(
    idx: &TapeIndex<'_, '_>,
    handle: u32,
    id: &str,
    html_mode: bool,
    quirks: bool,
) -> bool {
    if is_vns(handle) {
        return false;
    }
    let view = idx.element_view(handle);
    let ascii_ci = html_mode || view.is_html_ns();
    view.attr_value(b"id", ascii_ci).is_some_and(|val| {
        if quirks {
            val.eq_ignore_ascii_case(id.as_bytes())
        } else {
            val == id.as_bytes()
        }
    })
}

fn eval_attr_match(
    idx: &TapeIndex<'_, '_>,
    handle: u32,
    nt: &NameTest,
    op: AttrOp,
    want: &str,
    case: AttrCase,
    html_mode: bool,
) -> bool {
    if is_vns(handle) {
        return false;
    }
    let tape = idx.tape();
    let nodes = tape.nodes();
    let Some(&elem) = nodes.get(handle as usize) else {
        return false;
    };
    if elem.kind() != Some(NodeKind::Element) || !elem.has_attr_or_ns() {
        return false;
    }
    let Some(name) = nt.local.as_deref() else {
        return false;
    };
    let is_html = html_mode || elem.is_html_ns();
    let fold_name = is_html && !nt.ns_any && nt.ns_uri.is_none();
    let fold_val = match case {
        AttrCase::Sensitive => false,
        AttrCase::Insensitive => true,
        AttrCase::HtmlAuto => is_html && is_html_ci_attr(name.as_bytes()),
    };
    let fc = tape.first_content(handle);
    let mut cur = handle as usize + 2;
    while cur + 1 < fc {
        let (k_node, v_node) = (nodes[cur], nodes[cur + 1]);
        if !fold_name
            && nt.hash16 != 0
            && k_node.name_hash16() != 0
            && k_node.name_hash16() != nt.hash16
        {
            cur += 2;
            continue;
        }
        let (_, local) = NamespaceTable::split_qname(tape.raw_bytes(k_node).unwrap_or(b""));
        let name_ok = if fold_name {
            local.eq_ignore_ascii_case(name.as_bytes())
        } else {
            local == name.as_bytes()
        };
        if name_ok
            && (nt.ns_any
                || match nt.ns_uri.as_deref() {
                    None => attr_ns_uri(tape, handle, (cur + 1) as u32).is_empty(),
                    Some(u) => attr_ns_uri(tape, handle, (cur + 1) as u32) == u.as_bytes(),
                })
            && (op == AttrOp::Exists
                || match_attr_value(
                    tape.raw_bytes(v_node).unwrap_or(b""),
                    want.as_bytes(),
                    op,
                    fold_val,
                ))
        {
            return true;
        }
        cur += 2;
    }
    false
}

fn match_attr_value(val: &[u8], want: &[u8], op: AttrOp, ci: bool) -> bool {
    let eq = |a: &[u8], b: &[u8]| {
        if ci {
            a.eq_ignore_ascii_case(b)
        } else {
            a == b
        }
    };
    match op {
        AttrOp::Exists => true,
        AttrOp::Eq => eq(val, want),
        AttrOp::Includes => {
            !want.is_empty()
                && !want
                    .iter()
                    .any(|&b| matches!(b, b' ' | b'\t' | b'\r' | b'\n' | 0x0C))
                && val
                    .split(|&b| matches!(b, b' ' | b'\t' | b'\r' | b'\n' | 0x0C))
                    .any(|t| eq(t, want))
        }
        AttrOp::DashMatch => {
            eq(val, want)
                || (val.len() > want.len()
                    && val[want.len()] == b'-'
                    && eq(&val[..want.len()], want))
        }
        AttrOp::Prefix => {
            !want.is_empty() && val.len() >= want.len() && eq(&val[..want.len()], want)
        }
        AttrOp::Suffix => {
            !want.is_empty() && val.len() >= want.len() && eq(&val[val.len() - want.len()..], want)
        }
        AttrOp::Substring => {
            !want.is_empty()
                && val.len() >= want.len()
                && val.windows(want.len()).any(|w| eq(w, want))
        }
    }
}

#[inline]
fn matches_an_plus_b(index: i32, a: i32, b: i32) -> bool {
    if a == 0 {
        return index == b;
    }
    let (d, a) = (i64::from(index) - i64::from(b), i64::from(a));
    !((d < 0 && a > 0) || (d > 0 && a < 0)) && d % a == 0
}

pub(crate) fn eval_css_pseudo(
    ctx: &mut EvalCtx<'_, '_>,
    handle: u32,
    pseudo: &CssPseudo,
) -> Result<bool, NavError> {
    if is_vns(handle) {
        return Ok(false);
    }
    let nodes = ctx.idx.tape().nodes();
    if nodes.get(handle as usize).and_then(|n| n.kind()) != Some(NodeKind::Element) {
        return Ok(false);
    }
    match pseudo {
        CssPseudo::Root => {
            let p = ctx.idx.parent_of(handle);
            Ok(p.is_none()
                || p.is_some_and(|pi| nodes[pi as usize].kind() == Some(NodeKind::Document)))
        }
        CssPseudo::Empty => Ok(ctx.idx.element_view(handle).is_empty_element()),
        CssPseudo::Checked => {
            let v = ctx.idx.element_view(handle);
            let loc = v.local_name();
            if loc.eq_ignore_ascii_case(b"option") {
                return Ok(v.attr_value(b"selected", true).is_some());
            }
            if loc.eq_ignore_ascii_case(b"input") {
                let ty = v.attr_value(b"type", true).unwrap_or(b"");
                return Ok((ty.eq_ignore_ascii_case(b"checkbox")
                    || ty.eq_ignore_ascii_case(b"radio"))
                    && v.attr_value(b"checked", true).is_some());
            }
            Ok(false)
        }
        CssPseudo::Disabled | CssPseudo::Enabled => {
            let view = ctx.idx.element_view(handle);
            let loc = view.local_name();
            let is_ctrl = [
                b"button".as_slice(),
                b"input",
                b"select",
                b"textarea",
                b"optgroup",
                b"option",
                b"fieldset",
            ]
            .iter()
            .any(|&t| loc.eq_ignore_ascii_case(t));
            if !is_ctrl {
                return Ok(false);
            }
            let dis = is_element_disabled(ctx.idx, handle);
            Ok(if matches!(pseudo, CssPseudo::Disabled) {
                dis
            } else {
                !dis
            })
        }
        CssPseudo::Contains(sub) => {
            let mut text = String::new();
            ctx.idx.element_view(handle).collect_text(&mut text);
            Ok(text.contains(sub.as_str()))
        }
        _ => eval_css_structural(ctx, handle, pseudo),
    }
}

fn is_element_disabled(idx: &TapeIndex<'_, '_>, handle: u32) -> bool {
    let view = idx.element_view(handle);
    if view.attr_value(b"disabled", true).is_some() {
        return true;
    }
    let nodes = idx.tape().nodes();
    if view.local_name().eq_ignore_ascii_case(b"option")
        && let Some(p) = idx.parent_of(handle)
        && nodes.get(p as usize).and_then(|n| n.kind()) == Some(NodeKind::Element)
    {
        let pv = idx.element_view(p);
        if pv.local_name().eq_ignore_ascii_case(b"optgroup")
            && pv.attr_value(b"disabled", true).is_some()
        {
            return true;
        }
    }
    let mut cur = handle;
    while let Some(p) = idx.parent_of(cur) {
        if nodes.get(p as usize).and_then(|n| n.kind()) == Some(NodeKind::Element) {
            let pv = idx.element_view(p);
            if pv.local_name().eq_ignore_ascii_case(b"fieldset")
                && pv.attr_value(b"disabled", true).is_some()
            {
                let mut c = idx.first_content(p);
                let end = idx.node_end(p);
                let mut first_leg = None;
                while c < end {
                    if nodes[c as usize].kind() == Some(NodeKind::Element)
                        && idx
                            .element_view(c)
                            .local_name()
                            .eq_ignore_ascii_case(b"legend")
                    {
                        first_leg = Some(c);
                        break;
                    }
                    c = idx.node_end(c);
                }
                if first_leg != Some(cur) {
                    return true;
                }
            }
        }
        cur = p;
    }
    false
}

fn eval_css_structural(
    ctx: &mut EvalCtx<'_, '_>,
    handle: u32,
    pseudo: &CssPseudo,
) -> Result<bool, NavError> {
    let Some(parent) = ctx.idx.parent_of(handle) else {
        return Ok(false);
    };
    let nodes = ctx.idx.tape().nodes();
    let p_end = ctx.idx.node_end(parent);
    let my_view = ctx.idx.element_view(handle);
    let (my_local, my_uri) = (my_view.local_name(), my_view.ns_uri());
    let fold = ctx.html_mode || nodes[handle as usize].is_html_ns();
    let same_type = |cand: u32| {
        let v = ctx.idx.element_view(cand);
        (if fold {
            v.local_name().eq_ignore_ascii_case(my_local)
        } else {
            v.local_name() == my_local
        }) && v.ns_uri() == my_uri
    };
    let of_filter = match pseudo {
        CssPseudo::NthChild { of_filter, .. } => of_filter.as_deref(),
        _ => None,
    };
    if let Some(f) = of_filter
        && !eval_css_pred_single(ctx, handle, f)?
    {
        return Ok(false);
    }
    let by_type = matches!(
        pseudo,
        CssPseudo::FirstOfType
            | CssPseudo::LastOfType
            | CssPseudo::OnlyOfType
            | CssPseudo::NthOfType { .. }
    );
    let (mut pos, mut total) = (0i32, 0i32);
    let mut cur = ctx.idx.first_content(parent);
    while cur < p_end {
        if nodes[cur as usize].kind() == Some(NodeKind::Element) {
            let ok = if by_type {
                same_type(cur)
            } else if let Some(f) = of_filter {
                eval_css_pred_single(ctx, cur, f)?
            } else {
                true
            };
            if ok {
                total += 1;
                if cur == handle {
                    pos = total;
                }
            }
        }
        cur = ctx.idx.node_end(cur);
    }
    if pos == 0 {
        return Ok(false);
    }
    Ok(match *pseudo {
        CssPseudo::FirstChild | CssPseudo::FirstOfType => pos == 1,
        CssPseudo::LastChild | CssPseudo::LastOfType => pos == total,
        CssPseudo::OnlyChild | CssPseudo::OnlyOfType => total == 1,
        CssPseudo::NthChild { a, b, from_end, .. } | CssPseudo::NthOfType { a, b, from_end } => {
            matches_an_plus_b(if from_end { total - pos + 1 } else { pos }, a, b)
        }
        _ => false,
    })
}

pub(crate) fn eval_css_pred_single(
    ctx: &mut EvalCtx<'_, '_>,
    handle: u32,
    pred: &NavPred,
) -> Result<bool, NavError> {
    ctx.charge_step()?;
    match pred {
        NavPred::Bool(b) => Ok(*b),
        NavPred::Not(inner) => Ok(!eval_css_pred_single(ctx, handle, inner)?),
        NavPred::And(l, r) => {
            Ok(eval_css_pred_single(ctx, handle, l)? && eval_css_pred_single(ctx, handle, r)?)
        }
        NavPred::Or(l, r) => {
            Ok(eval_css_pred_single(ctx, handle, l)? || eval_css_pred_single(ctx, handle, r)?)
        }
        NavPred::NodeTest(nt) => Ok(matches_node_test(ctx.idx, handle, NavAxis::Child, nt)),
        NavPred::AttrMatch {
            name,
            op,
            value,
            case,
        } => Ok(eval_attr_match(
            ctx.idx,
            handle,
            name,
            *op,
            value,
            *case,
            ctx.html_mode,
        )),
        NavPred::Class(c) => Ok(eval_class_match(
            ctx.idx,
            handle,
            c,
            ctx.html_mode,
            ctx.quirks_mode,
        )),
        NavPred::Id(id) => Ok(eval_id_match(
            ctx.idx,
            handle,
            id,
            ctx.html_mode,
            ctx.quirks_mode,
        )),
        NavPred::CssPseudo(p) => eval_css_pseudo(ctx, handle, p),
        NavPred::RelativeHas { scope, sub } => eval_relative_has_contains(ctx, *scope, sub, handle),
        NavPred::Query { plan, .. } => Ok(!eval_plan_from(ctx, &[handle], plan)?.is_empty()),
        _ => Ok(false),
    }
}

// ================================================================================================
// `no_std` IEEE-754 helpers + W3C XPath 1.0 value model, existential cmp, and 27 §4 functions
// ================================================================================================

#[inline]
pub(crate) fn floor_f64(x: f64) -> f64 {
    if x.is_nan() || x.is_infinite() || x == 0.0 || x.abs() >= 4_503_599_627_370_496.0 {
        return x;
    }
    let t = (x as i64) as f64;
    if t > x { t - 1.0 } else { t }
}

#[inline]
pub(crate) fn ceil_f64(x: f64) -> f64 {
    if x.is_nan() || x.is_infinite() || x == 0.0 || x.abs() >= 4_503_599_627_370_496.0 {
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
    if x.is_nan() || x.is_infinite() || x == 0.0 || x.abs() >= 4_503_599_627_370_496.0 {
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
            Ok(XPathVal::Bool(cmp_xpath(ctx.idx, *op, &lv, &rv)))
        }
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

fn cmp_xpath(idx: &TapeIndex<'_, '_>, op: NavCmpOp, lhs: &XPathVal, rhs: &XPathVal) -> bool {
    let is_eq = matches!(op, NavCmpOp::Eq | NavCmpOp::Ne);
    match (lhs, rhs) {
        (XPathVal::NodeSet(ls), XPathVal::NodeSet(rs)) => ls.iter().any(|&a| {
            let sa = idx.xpath_string_value(a);
            rs.iter().any(|&b| {
                let sb = idx.xpath_string_value(b);
                if is_eq {
                    (sa == sb) == (op == NavCmpOp::Eq)
                } else {
                    cmp_num(op, parse_xpath_number(&sa), parse_xpath_number(&sb))
                }
            })
        }),
        (XPathVal::NodeSet(ls), XPathVal::Bool(rb)) => cmp_xpath(
            idx,
            op,
            &XPathVal::Bool(!ls.is_empty()),
            &XPathVal::Bool(*rb),
        ),
        (XPathVal::NodeSet(ls), XPathVal::Num(rn)) => ls
            .iter()
            .any(|&a| cmp_num(op, parse_xpath_number(&idx.xpath_string_value(a)), *rn)),
        (XPathVal::NodeSet(ls), XPathVal::Str(rs)) => {
            let rn = if is_eq { 0.0 } else { parse_xpath_number(rs) };
            ls.iter().any(|&a| {
                let sa = idx.xpath_string_value(a);
                if is_eq {
                    (sa == *rs) == (op == NavCmpOp::Eq)
                } else {
                    cmp_num(op, parse_xpath_number(&sa), rn)
                }
            })
        }
        (_, XPathVal::NodeSet(_)) => cmp_xpath(idx, flip_cmp(op), rhs, lhs),
        _ if !is_eq => cmp_num(op, lhs.to_num(idx), rhs.to_num(idx)),
        _ if matches!(lhs, XPathVal::Bool(_)) || matches!(rhs, XPathVal::Bool(_)) => {
            (lhs.to_bool() == rhs.to_bool()) == (op == NavCmpOp::Eq)
        }
        _ if matches!(lhs, XPathVal::Num(_)) || matches!(rhs, XPathVal::Num(_)) => {
            cmp_num(op, lhs.to_num(idx), rhs.to_num(idx))
        }
        _ => (lhs.to_string(idx) == rhs.to_string(idx)) == (op == NavCmpOp::Eq),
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
            match arg(0)? {
                XPathVal::NodeSet(ns) => {
                    for h in ns {
                        ids.extend(
                            idx.xpath_string_value(h)
                                .split(is_xml_ws)
                                .filter(|s| !s.is_empty())
                                .map(String::from),
                        );
                    }
                }
                other => ids.extend(
                    other
                        .to_string(idx)
                        .split(is_xml_ws)
                        .filter(|s| !s.is_empty())
                        .map(String::from),
                ),
            }
            let mut out = Vec::new();
            if !ids.is_empty() {
                for (i, n) in idx.tape().nodes().iter().enumerate() {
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

// ================================================================================================
// RFC 9535 JSONPath strict value semantics (`Nothing != null`) and 5 §2.4 functions
// ================================================================================================

#[derive(Debug, Clone)]
enum JsonVal {
    Nothing,
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    NodeRef(u32),
    Nodes(Vec<u32>),
}

impl JsonVal {
    fn from_tape(tape: &TreeTape<'_>, idx: u32) -> Self {
        let Some(&n) = tape.nodes().get(idx as usize) else {
            return Self::Nothing;
        };
        match n.kind() {
            Some(NodeKind::Null) => Self::Null,
            Some(NodeKind::False) => Self::Bool(false),
            Some(NodeKind::True) => Self::Bool(true),
            Some(NodeKind::Int) => Self::Int(n.lo() as i64),
            Some(NodeKind::Uint) => {
                if n.lo() <= i64::MAX as u64 {
                    Self::Int(n.lo() as i64)
                } else {
                    Self::Float(n.lo() as f64)
                }
            }
            Some(NodeKind::Float) => Self::Float(f64::from_bits(n.lo())),
            Some(NodeKind::Number) => {
                let s = core::str::from_utf8(tape.raw_bytes(n).unwrap_or(b"")).unwrap_or("");
                if (n.flags() & node_flags::HAS_FRAC_OR_EXP) == 0
                    && let Ok(i) = s.parse::<i64>()
                {
                    Self::Int(i)
                } else {
                    s.parse::<f64>().map_or(Self::Nothing, Self::Float)
                }
            }
            Some(NodeKind::String) => Self::Str(decode_node_str(tape, n).into_owned()),
            _ => Self::NodeRef(idx),
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::Int(i) => Some(i as f64),
            Self::Float(f) => Some(f),
            _ => None,
        }
    }
}

pub(crate) fn eval_json_pred(
    ctx: &mut EvalCtx<'_, '_>,
    node: u32,
    pred: &NavPred,
) -> Result<bool, NavError> {
    ctx.charge_step()?;
    match pred {
        NavPred::Bool(b) => Ok(*b),
        NavPred::Not(e) => Ok(!eval_json_pred(ctx, node, e)?),
        NavPred::And(l, r) => Ok(eval_json_pred(ctx, node, l)? && eval_json_pred(ctx, node, r)?),
        NavPred::Or(l, r) => Ok(eval_json_pred(ctx, node, l)? || eval_json_pred(ctx, node, r)?),
        NavPred::CmpJson(op, l, r) => {
            let (lv, rv) = (eval_json_val(ctx, node, l)?, eval_json_val(ctx, node, r)?);
            Ok(cmp_json(ctx.idx.tape(), *op, &lv, &rv))
        }
        NavPred::Query { plan, .. } => Ok(!eval_plan_from(ctx, &[node], plan)?.is_empty()),
        NavPred::IRegexpMatch {
            input,
            pattern,
            anchored,
        } => eval_json_iregexp(ctx, node, input, pattern, *anchored),
        _ => Ok(false),
    }
}

fn match_iregexp_cached(
    ctx: &mut EvalCtx<'_, '_>,
    input: &str,
    pattern: &str,
    anchored: bool,
) -> bool {
    let run = |re: &IRegexp| {
        if anchored {
            re.is_full_match(input)
        } else {
            re.is_search_match(input)
        }
    };
    if let Some(cached) = ctx.iregexp_cache.get(pattern) {
        return cached.as_ref().is_some_and(run);
    }
    let compiled = IRegexp::compile(pattern);
    let matched = compiled.as_ref().is_some_and(run);
    if ctx.iregexp_cache.len() < MAX_IREGEXP_CACHE {
        ctx.iregexp_cache.insert(String::from(pattern), compiled);
    }
    matched
}

fn eval_json_iregexp(
    ctx: &mut EvalCtx<'_, '_>,
    node: u32,
    input: &NavPred,
    pattern: &NavPred,
    anchored: bool,
) -> Result<bool, NavError> {
    let JsonVal::Str(s) = eval_json_val(ctx, node, input)? else {
        return Ok(false);
    };
    if let NavPred::String(lit) = pattern {
        return Ok(match_iregexp_cached(ctx, &s, lit, anchored));
    }
    let JsonVal::Str(p) = eval_json_val(ctx, node, pattern)? else {
        return Ok(false);
    };
    Ok(match_iregexp_cached(ctx, &s, &p, anchored))
}

fn eval_json_nodes(
    ctx: &mut EvalCtx<'_, '_>,
    node: u32,
    expr: &NavPred,
) -> Result<Vec<u32>, NavError> {
    match expr {
        NavPred::Query { plan, .. } => eval_plan_from(ctx, &[node], plan),
        other => Ok(match eval_json_val(ctx, node, other)? {
            JsonVal::Nodes(ns) => ns,
            _ => Vec::new(),
        }),
    }
}

fn eval_json_val(
    ctx: &mut EvalCtx<'_, '_>,
    node: u32,
    expr: &NavPred,
) -> Result<JsonVal, NavError> {
    ctx.charge_step()?;
    match expr {
        NavPred::Null => Ok(JsonVal::Null),
        NavPred::Bool(b) => Ok(JsonVal::Bool(*b)),
        NavPred::Int(i) => Ok(JsonVal::Int(*i)),
        NavPred::Number(f) => Ok(JsonVal::Float(*f)),
        NavPred::String(s) => Ok(JsonVal::Str(s.clone())),
        NavPred::Query { plan, singular } => {
            let ns = eval_plan_from(ctx, &[node], plan)?;
            Ok(if *singular {
                if ns.len() == 1 {
                    JsonVal::from_tape(ctx.idx.tape(), ns[0])
                } else {
                    JsonVal::Nothing
                }
            } else {
                JsonVal::Nodes(ns)
            })
        }
        NavPred::JsonPathFunc(func, args) => match (func, args.as_slice()) {
            (JsonPathFunc::Length, [a]) => Ok(match eval_json_val(ctx, node, a)? {
                JsonVal::Str(s) => JsonVal::Int(s.chars().count() as i64),
                JsonVal::NodeRef(i) => ctx
                    .idx
                    .tape()
                    .container_len(i)
                    .map_or(JsonVal::Nothing, |n| JsonVal::Int(i64::from(n))),
                _ => JsonVal::Nothing,
            }),
            (JsonPathFunc::Count, [a]) => {
                Ok(JsonVal::Int(eval_json_nodes(ctx, node, a)?.len() as i64))
            }
            (JsonPathFunc::Value, [a]) => {
                let ns = eval_json_nodes(ctx, node, a)?;
                Ok(if ns.len() == 1 {
                    JsonVal::from_tape(ctx.idx.tape(), ns[0])
                } else {
                    JsonVal::Nothing
                })
            }
            _ => Ok(JsonVal::Nothing),
        },
        _ => Ok(JsonVal::Nothing),
    }
}

fn cmp_json(tape: &TreeTape<'_>, op: NavCmpOp, l: &JsonVal, r: &JsonVal) -> bool {
    match op {
        NavCmpOp::Eq => json_eq(tape, l, r),
        NavCmpOp::Ne => !json_eq(tape, l, r),
        NavCmpOp::Lt => json_lt(l, r),
        NavCmpOp::Le => json_lt(l, r) || json_eq(tape, l, r),
        NavCmpOp::Gt => json_lt(r, l),
        NavCmpOp::Ge => json_lt(r, l) || json_eq(tape, l, r),
    }
}

fn json_lt(l: &JsonVal, r: &JsonVal) -> bool {
    match (l, r) {
        (JsonVal::Int(a), JsonVal::Int(b)) => a < b,
        (JsonVal::Str(a), JsonVal::Str(b)) => a < b,
        _ => l.as_f64().zip(r.as_f64()).is_some_and(|(a, b)| a < b),
    }
}

fn json_eq(tape: &TreeTape<'_>, l: &JsonVal, r: &JsonVal) -> bool {
    match (l, r) {
        (JsonVal::Nothing, JsonVal::Nothing) | (JsonVal::Null, JsonVal::Null) => true,
        (JsonVal::Bool(a), JsonVal::Bool(b)) => a == b,
        (JsonVal::Int(a), JsonVal::Int(b)) => a == b,
        (JsonVal::Str(a), JsonVal::Str(b)) => a == b,
        (JsonVal::NodeRef(a), JsonVal::NodeRef(b)) => tape_deep_eq(tape, *a, *b, 0),
        _ => l.as_f64().zip(r.as_f64()).is_some_and(|(a, b)| a == b),
    }
}

fn tape_deep_eq(tape: &TreeTape<'_>, a: u32, b: u32, depth: usize) -> bool {
    if a == b {
        return true;
    }
    if depth > 64 {
        return false;
    }
    let nodes = tape.nodes();
    let step = |u: usize| {
        u + if nodes[u].is_container() {
            nodes[u].n() as usize
        } else {
            1
        }
    };
    match (
        nodes.get(a as usize).and_then(|n| n.kind()),
        nodes.get(b as usize).and_then(|n| n.kind()),
    ) {
        (Some(NodeKind::Array), Some(NodeKind::Array)) => {
            let len = tape.container_len(a).unwrap_or(0);
            if len != tape.container_len(b).unwrap_or(0) {
                return false;
            }
            let (mut ca, mut cb) = (a as usize + 1, b as usize + 1);
            for _ in 0..len {
                if !tape_deep_eq(tape, ca as u32, cb as u32, depth + 1) {
                    return false;
                }
                (ca, cb) = (step(ca), step(cb));
            }
            true
        }
        (Some(NodeKind::Object), Some(NodeKind::Object)) => {
            let ma = resolved_object_members(tape, a);
            let mb = resolved_object_members(tape, b);
            ma.len() == mb.len()
                && ma
                    .iter()
                    .zip(&mb)
                    .all(|((ka, va), (kb, vb))| ka == kb && tape_deep_eq(tape, *va, *vb, depth + 1))
        }
        _ => json_eq(
            tape,
            &JsonVal::from_tape(tape, a),
            &JsonVal::from_tape(tape, b),
        ),
    }
}

fn resolved_object_members<'a>(tape: &'a TreeTape<'_>, obj: u32) -> Vec<(Cow<'a, str>, u32)> {
    let nodes = tape.nodes();
    let end = obj as usize + nodes[obj as usize].n() as usize;
    let mut entries: Vec<(Cow<'a, str>, usize, u32)> =
        Vec::with_capacity(tape.container_len(obj).unwrap_or(0) as usize);
    let mut c = obj as usize + 1;
    let mut ord = 0usize;
    while c + 1 < end {
        let val = (c + 1) as u32;
        entries.push((decode_node_str(tape, nodes[c]), ord, val));
        ord += 1;
        c = (c + 1)
            + if nodes[c + 1].is_container() {
                nodes[c + 1].n() as usize
            } else {
                1
            };
    }
    entries.sort_unstable_by(|x, y| x.0.cmp(&y.0).then_with(|| x.1.cmp(&y.1)));
    let mut out: Vec<(Cow<'a, str>, u32)> = Vec::with_capacity(entries.len());
    for (k, _, v) in entries {
        if let Some(last) = out.last_mut()
            && last.0 == k
        {
            last.1 = v;
        } else {
            out.push((k, v));
        }
    }
    out
}

#[inline]
pub(crate) fn match_json_key(tape: &TreeTape<'_>, key_node: Node, want: &str, hash16: u16) -> bool {
    if key_node.kind() != Some(NodeKind::String) {
        return false;
    }
    if (key_node.flags() & node_flags::NEEDS_DECODE) == 0 {
        let kh = key_node.name_hash16();
        return (kh == 0 || hash16 == 0 || kh == hash16)
            && tape.raw_bytes(key_node) == Some(want.as_bytes());
    }
    decode_node_str(tape, key_node).as_ref() == want
}
