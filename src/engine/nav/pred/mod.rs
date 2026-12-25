//! Predicate and expression evaluators for XPath 1.0, RFC 9535 JSONPath, and CSS Selectors.

#![forbid(unsafe_code)]

mod css;
mod jsonpath;
mod xpath;

use crate::ir::nav::{NameTest, NavAxis, NodeTest};
use crate::model::facts::NamespaceTable;
use crate::model::{Node, NodeKind, NodeRole, node_ns};

use super::index::{TapeIndex, attr_ns_uri, elem_ns_uri, elem_tag_qname, is_vns};

pub(crate) use css::eval_css_pred_single;
pub(crate) use jsonpath::{eval_json_pred, match_json_key};
pub(crate) use xpath::{XPathVal, eval_xpath_expr, eval_xpath_pred};

#[inline]
pub(crate) const fn elem_allows_html_ci(elem: Node, html_mode: bool) -> bool {
    elem.is_html_ns() || (html_mode && elem.ns_id() == node_ns::NONE)
}

#[inline]
fn match_name_test<'a>(
    node: Node,
    qname: &[u8],
    nt: &NameTest,
    get_uri: impl FnOnce() -> &'a [u8],
) -> bool {
    if nt.hash16 != 0 {
        let nh = node.name_hash16();
        if nh != 0 && nh != nt.hash16 {
            return false;
        }
    }
    if let Some(want) = &nt.local {
        let (_, local) = NamespaceTable::split_qname(qname);
        let fold = nt.ascii_ci && elem_allows_html_ci(node, true);
        let ok = if fold {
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
            None => get_uri().is_empty(),
            Some(u) => get_uri() == u.as_bytes(),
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
                && match_name_test(node, elem_tag_qname(tape, handle), nt, || {
                    elem_ns_uri(tape, handle)
                })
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
            match_name_test(node, qname, nt, || {
                let owner = idx.parent_of(handle).unwrap_or(0);
                attr_ns_uri(tape, owner, handle)
            })
        }
        NodeTest::Namespace(_)
        | NodeTest::Key { .. }
        | NodeTest::Index(_)
        | NodeTest::Slice { .. } => false,
    }
}
