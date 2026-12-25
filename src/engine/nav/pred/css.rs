//! CSS Selectors Level 4 attribute, class, id, and pseudo-class matchers.

#![forbid(unsafe_code)]

use alloc::string::String;

use crate::ir::nav::{AttrCase, AttrOp, CssPseudo, NameTest, NavAxis, NavPred};
use crate::model::NodeKind;
use crate::model::facts::NamespaceTable;

use super::super::NavError;
use super::super::eval::{EvalCtx, eval_plan_from, eval_relative_has_contains};
use super::super::index::{ElementView, TapeIndex, attr_ns_uri, is_vns};
use super::{elem_allows_html_ci, matches_node_test};

/// HTML Living Standard §4.16.3: 46 HTML attribute names matching ASCII case-insensitively
/// (strictly sorted in ASCII lexicographical order for O(log 46) binary search).
const HTML_CI_ATTRS: [&[u8]; 46] = [
    b"accept",
    b"accept-charset",
    b"align",
    b"alink",
    b"axis",
    b"bgcolor",
    b"charset",
    b"checked",
    b"clear",
    b"codetype",
    b"color",
    b"compact",
    b"declare",
    b"defer",
    b"dir",
    b"direction",
    b"disabled",
    b"enctype",
    b"face",
    b"frame",
    b"hreflang",
    b"http-equiv",
    b"lang",
    b"language",
    b"link",
    b"media",
    b"method",
    b"multiple",
    b"nohref",
    b"noresize",
    b"noshade",
    b"nowrap",
    b"readonly",
    b"rel",
    b"rev",
    b"rules",
    b"scope",
    b"scrolling",
    b"selected",
    b"shape",
    b"target",
    b"text",
    b"type",
    b"valign",
    b"valuetype",
    b"vlink",
];

#[inline(always)]
const fn html_ci_hash6(s: &[u8]) -> u32 {
    let len = s.len();
    if len == 0 {
        return 0;
    }
    let (a, b) = ((s[0] | 0x20) as u32, (s[len - 1] | 0x20) as u32);
    (a.wrapping_mul(31) ^ b.wrapping_mul(17) ^ (len as u32).wrapping_mul(7)) & 63
}

const HTML_CI_ATTR_MASK: u64 = {
    let (mut mask, mut i) = (0u64, 0usize);
    while i < HTML_CI_ATTRS.len() {
        mask |= 1u64 << html_ci_hash6(HTML_CI_ATTRS[i]);
        i += 1;
    }
    mask
};

#[inline]
pub(crate) fn is_html_ci_attr(name: &[u8]) -> bool {
    let len = name.len();
    if !(3..=14).contains(&len) || (HTML_CI_ATTR_MASK & (1u64 << html_ci_hash6(name))) == 0 {
        return false;
    }
    let mut lower = [0u8; 14];
    for (dst, &b) in lower[..len].iter_mut().zip(name) {
        *dst = b.to_ascii_lowercase();
    }
    HTML_CI_ATTRS.binary_search(&&lower[..len]).is_ok()
}

pub(crate) fn eval_simple_attr(
    idx: &TapeIndex<'_, '_>,
    handle: u32,
    attr: &[u8],
    want: &str,
    split_ws: bool,
    html_mode: bool,
    quirks: bool,
) -> bool {
    if (split_ws && want.is_empty()) || is_vns(handle) {
        return false;
    }
    let Some(&elem) = idx.tape().nodes().get(handle as usize) else {
        return false;
    };
    let cmp = |t: &[u8]| {
        if quirks {
            t.eq_ignore_ascii_case(want.as_bytes())
        } else {
            t == want.as_bytes()
        }
    };
    idx.element_view(handle)
        .attr_value(attr, elem_allows_html_ci(elem, html_mode))
        .is_some_and(|val| {
            if split_ws {
                val.split(|&b| matches!(b, b' ' | b'\t' | b'\r' | b'\n' | 0x0C))
                    .any(cmp)
            } else {
                cmp(val)
            }
        })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_attr_match(
    idx: &TapeIndex<'_, '_>,
    handle: u32,
    nt: &NameTest,
    op: AttrOp,
    want: &str,
    case: AttrCase,
    html_mode: bool,
    allow_html_fold: bool,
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
    let is_html = allow_html_fold && elem_allows_html_ci(elem, html_mode);
    let fold_name = is_html && !nt.ns_any && nt.ns_uri.is_none();
    let fc = tape.first_content(handle);
    let mut cur = handle as usize + 2;
    while cur + 1 < fc {
        let (k_node, v_node) = (nodes[cur], nodes[cur + 1]);
        if nt.hash16 != 0 && k_node.name_hash16() != 0 && k_node.name_hash16() != nt.hash16 {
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
        {
            if op == AttrOp::Exists {
                return true;
            }
            let fold_val = match case {
                AttrCase::Sensitive => false,
                AttrCase::Insensitive => true,
                AttrCase::HtmlAuto => is_html && is_html_ci_attr(name.as_bytes()),
            };
            if match_attr_value(
                tape.raw_bytes(v_node).unwrap_or(b""),
                want.as_bytes(),
                op,
                fold_val,
            ) {
                return true;
            }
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
            let dis = is_element_disabled(ctx, handle)?;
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

fn is_element_disabled(ctx: &mut EvalCtx<'_, '_>, handle: u32) -> Result<bool, NavError> {
    let idx = ctx.idx;
    let view = idx.element_view(handle);
    if view.attr_value(b"disabled", true).is_some() {
        return Ok(true);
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
            return Ok(true);
        }
    }
    let mut cur = handle;
    while let Some(p) = idx.parent_of(cur) {
        ctx.charge_step()?;
        if nodes.get(p as usize).and_then(|n| n.kind()) == Some(NodeKind::Element) {
            let pv = idx.element_view(p);
            if pv.local_name().eq_ignore_ascii_case(b"fieldset")
                && pv.attr_value(b"disabled", true).is_some()
            {
                let mut c = idx.first_content(p);
                let end = idx.node_end(p);
                let mut first_leg = None;
                while c < end {
                    ctx.charge_step()?;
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
                    return Ok(true);
                }
            }
        }
        cur = p;
    }
    Ok(false)
}

fn match_structural_pos(pseudo: &CssPseudo, pos: i32, total: i32) -> bool {
    match *pseudo {
        CssPseudo::FirstChild | CssPseudo::FirstOfType => pos == 1,
        CssPseudo::LastChild | CssPseudo::LastOfType => pos == total,
        CssPseudo::OnlyChild | CssPseudo::OnlyOfType => total == 1,
        CssPseudo::NthChild { a, b, from_end, .. } | CssPseudo::NthOfType { a, b, from_end } => {
            matches_an_plus_b(if from_end { total - pos + 1 } else { pos }, a, b)
        }
        _ => false,
    }
}

fn eval_css_structural(
    ctx: &mut EvalCtx<'_, '_>,
    handle: u32,
    pseudo: &CssPseudo,
) -> Result<bool, NavError> {
    let Some(parent) = ctx.idx.parent_of(handle) else {
        return Ok(false);
    };
    let of_filter = match pseudo {
        CssPseudo::NthChild { of_filter, .. } => of_filter.as_deref(),
        _ => None,
    };
    let by_type = matches!(
        pseudo,
        CssPseudo::FirstOfType
            | CssPseudo::LastOfType
            | CssPseudo::OnlyOfType
            | CssPseudo::NthOfType { .. }
    );
    // O(K) cached child-element index for unfiltered child-position pseudo-classes.
    if !by_type && of_filter.is_none() {
        let children = ctx.child_elements(parent)?;
        let Ok(idx_pos) = children.binary_search(&handle) else {
            return Ok(false);
        };
        return Ok(match_structural_pos(
            pseudo,
            (idx_pos + 1) as i32,
            children.len() as i32,
        ));
    }
    if let Some(f) = of_filter
        && !eval_css_pred_single(ctx, handle, f)?
    {
        return Ok(false);
    }
    let nodes = ctx.idx.tape().nodes();
    let p_end = ctx.idx.node_end(parent);
    let my_view = ctx.idx.element_view(handle);
    let (my_local, my_uri) = (my_view.local_name(), my_view.ns_uri());
    let fold = elem_allows_html_ci(nodes[handle as usize], ctx.html_mode);
    let same_type = |cand: u32| {
        let v = ctx.idx.element_view(cand);
        (if fold {
            v.local_name().eq_ignore_ascii_case(my_local)
        } else {
            v.local_name() == my_local
        }) && v.ns_uri() == my_uri
    };
    let stop_at_self = matches!(
        pseudo,
        CssPseudo::FirstChild
            | CssPseudo::FirstOfType
            | CssPseudo::NthChild {
                from_end: false,
                ..
            }
            | CssPseudo::NthOfType {
                from_end: false,
                ..
            }
    );
    let (mut pos, mut total) = (0i32, 0i32);
    let mut cur = ctx.idx.first_content(parent);
    while cur < p_end {
        ctx.charge_step()?;
        if nodes[cur as usize].kind() == Some(NodeKind::Element) {
            let ok = if cur == handle {
                true
            } else if by_type {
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
                    if stop_at_self {
                        break;
                    }
                } else if (matches!(pseudo, CssPseudo::OnlyOfType) && total > 1)
                    || (matches!(pseudo, CssPseudo::LastOfType) && pos > 0)
                {
                    return Ok(false);
                }
            }
        }
        cur = ctx.idx.node_end(cur);
    }
    if pos == 0 {
        return Ok(false);
    }
    Ok(match_structural_pos(pseudo, pos, total))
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
            true,
        )),
        NavPred::Class(c) => Ok(eval_simple_attr(
            ctx.idx,
            handle,
            b"class",
            c,
            true,
            ctx.html_mode,
            ctx.quirks_mode,
        )),
        NavPred::Id(id) => Ok(eval_simple_attr(
            ctx.idx,
            handle,
            b"id",
            id,
            false,
            ctx.html_mode,
            ctx.quirks_mode,
        )),
        NavPred::CssPseudo(p) => eval_css_pseudo(ctx, handle, p),
        NavPred::RelativeHas { scope, sub } => eval_relative_has_contains(ctx, *scope, sub, handle),
        NavPred::Query { plan, .. } => Ok(!eval_plan_from(ctx, &[handle], plan)?.is_empty()),
        _ => Ok(false),
    }
}
