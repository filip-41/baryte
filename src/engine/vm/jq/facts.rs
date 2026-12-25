//! Semantic `.@fact` and `.&attr` step evaluation over attached [`TreeTape`]s and [`TreeFacts`].

use alloc::string::String;
use alloc::vec::Vec;

use crate::model::facts::{FactKind, NamespaceTable};
use crate::model::{Node, NodeKind as NK, TreeTape};

use super::super::store::{VmStore, tape_key_bytes};
use super::super::value::ValueHandle as VH;

#[inline]
fn element_range(nodes: &[Node], nidx: usize) -> Option<(usize, usize)> {
    let &node = nodes.get(nidx)?;
    (node.kind() == Some(NK::Element)).then(|| {
        (
            nidx + 1,
            nidx.saturating_add(node.n() as usize).min(nodes.len()),
        )
    })
}

#[inline]
fn alloc_tape_str(tape: &TreeTape<'_>, node: Node, store: &mut VmStore<'_>) -> VH {
    let b = tape_key_bytes(tape, node, &mut Vec::new()).to_vec();
    store.alloc_owned_str(&b)
}

/// Evaluates semantic fact `.@fact` or XML attribute `.&attr` step on a `TreeNode` handle.
pub(crate) fn eval_fact_step(
    target: VH,
    name: &str,
    is_attr: bool,
    store: &mut VmStore<'_>,
) -> Result<VH, String> {
    let Some((tid, nidx)) = target.as_tree_node() else {
        return Ok(VH::NULL);
    };
    let Some(att) = store.clone_attached_tape(tid) else {
        return Ok(VH::NULL);
    };
    let (tape, nodes) = (att.as_tape(), att.as_tape().nodes());
    if nodes.get(nidx as usize).is_none() {
        return Ok(VH::NULL);
    }

    if is_attr {
        let Some((tag_idx, end)) = element_range(nodes, nidx as usize) else {
            return Ok(VH::NULL);
        };
        let (mut cur, mut tmp) = (tag_idx + 1, Vec::new());
        while cur + 1 < end && nodes[cur + 1].kind() == Some(NK::Attr) {
            if tape_key_bytes(tape, nodes[cur], &mut tmp) == name.as_bytes() {
                return Ok(alloc_tape_str(tape, nodes[cur + 1], store));
            }
            cur += 2;
        }
        return Ok(VH::NULL);
    }

    let facts = store.tape_facts(tid);
    match name {
        "name" => Ok(element_range(nodes, nidx as usize)
            .and_then(|(t, _)| nodes.get(t).copied())
            .map_or(VH::NULL, |tn| alloc_tape_str(tape, tn, store))),
        "attrs" => {
            let Some((tag_idx, end)) = element_range(nodes, nidx as usize) else {
                return Ok(VH::NULL);
            };
            let (mut cur, mut entries) = (tag_idx + 1, Vec::new());
            while cur + 1 < end && nodes[cur + 1].kind() == Some(NK::Attr) {
                entries.push((
                    alloc_tape_str(tape, nodes[cur], store),
                    alloc_tape_str(tape, nodes[cur + 1], store),
                ));
                cur += 2;
            }
            Ok(store.alloc_object(entries))
        }
        "content" => {
            let Some((start, end)) = element_range(nodes, nidx as usize) else {
                return Ok(VH::NULL);
            };
            let (mut text, mut tmp) = (Vec::new(), Vec::new());
            for &ch in &nodes[start..end] {
                if ch.kind() == Some(NK::Text) {
                    text.extend_from_slice(tape_key_bytes(tape, ch, &mut tmp));
                }
            }
            Ok(store.alloc_owned_str(&text))
        }
        "namespace" => {
            if let Some((tag_idx, _)) = element_range(nodes, nidx as usize)
                && let Some(ns) = tape.ns_scopes()
                && let Some(&tn) = nodes.get(tag_idx)
            {
                let mut tmp = Vec::new();
                let (prefix, _) = NamespaceTable::split_qname(tape_key_bytes(tape, tn, &mut tmp));
                if let Some(uri) = ns
                    .resolve_in_scope(nidx, prefix)
                    .and_then(|id| ns.uri_bytes(id))
                {
                    let ub = uri.to_vec();
                    return Ok(store.alloc_owned_str(&ub));
                }
            }
            Ok(VH::NULL)
        }
        "comment" | "comment_head" | "head_comment" | "comment_inline" | "inline_comment"
        | "comment_foot" | "foot_comment" => {
            let items: Vec<Vec<u8>> = facts
                .into_iter()
                .flat_map(|f| {
                    f.entries()
                        .iter()
                        .filter(move |e| e.node == nidx)
                        .filter_map(move |e| match e.kind {
                            FactKind::Comment(sp) => {
                                sp.resolve(tape.src(), f.arena()).map(<[u8]>::to_vec)
                            }
                            _ => None,
                        })
                })
                .collect();
            Ok(if items.is_empty() {
                VH::NULL
            } else {
                let hs = items.iter().map(|b| store.alloc_owned_str(b)).collect();
                store.alloc_array(hs)
            })
        }
        "tag" | "anchor" | "alias" | "doctype" | "cdata" | "style" | "pi" => {
            if let Some(f) = facts {
                for ent in f.entries().iter().filter(|e| e.node == nidx) {
                    match (name, ent.kind) {
                        ("tag", FactKind::YamlTag(sp))
                        | ("anchor", FactKind::YamlAnchor(sp))
                        | ("alias", FactKind::YamlAlias(sp))
                        | ("doctype", FactKind::XmlDoctype(sp))
                        | ("cdata", FactKind::XmlCdata(sp)) => {
                            if let Some(b) = sp.resolve(tape.src(), f.arena()) {
                                let owned = b.to_vec();
                                return Ok(store.alloc_owned_str(&owned));
                            }
                        }
                        ("style", FactKind::Style(st)) => {
                            return Ok(store.alloc_owned_str(st.as_str().as_bytes()));
                        }
                        _ => {}
                    }
                }
            }
            Ok(VH::NULL)
        }
        _ => Err(alloc::format!("unknown fact .@{name}")),
    }
}
