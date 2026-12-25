//! Semantic `.@fact` and `.&attr` step evaluation over attached [`TreeTape`]s and [`TreeFacts`].

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::model::facts::{FactKind, NamespaceTable};
use crate::model::{Node, NodeKind as NK, TreeTape};

use super::super::store::{VmStore, tape_key_bytes};
use super::super::value::{ArenaSlotKind as ASK, FactOverlay, ValueHandle as VH, ValueTag as VT};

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

#[inline]
pub(crate) fn canonical_fact_name(raw: &str) -> &str {
    let s = raw.strip_prefix('@').unwrap_or(raw);
    match s {
        "comment_head" | "head_comment" => "comment",
        "inline_comment" => "comment_inline",
        "foot_comment" => "comment_foot",
        other => other,
    }
}

#[inline]
fn is_repeated_fact(name: &str) -> bool {
    matches!(
        name,
        "comment" | "comment_inline" | "comment_foot" | "pi" | "directives" | "attrs"
    )
}

/// Attaches immutable fact/attribute annotations onto `base` (`expr with { @k: v, &a: v }`).
pub(crate) fn apply_with_facts(
    base: VH,
    entries: Vec<(String, bool, VH)>,
    store: &mut VmStore<'_>,
) -> Result<VH, String> {
    if base.tag() == VT::Absent {
        return Ok(VH::ABSENT);
    }
    let (inner, mut facts, mut attrs) = if base.tag() == VT::Annotated
        && let Some(slot) = base.arena_slot()
        && let Some(ASK::Annotated(ov)) = store.arena.slot(slot).map(|s| &s.kind)
    {
        (ov.inner, ov.facts.clone(), ov.attrs.clone())
    } else {
        (base, Vec::new(), Vec::new())
    };
    for (raw_name, is_attr, val) in entries {
        if val.tag() == VT::Absent {
            continue;
        }
        if is_attr {
            let name = String::from(raw_name.strip_prefix('&').unwrap_or(&raw_name));
            if let Some(pos) = attrs.iter().position(|(k, _)| k == &name) {
                attrs[pos].1 = val;
            } else {
                attrs.push((name, val));
            }
        } else {
            let name = String::from(canonical_fact_name(&raw_name));
            if matches!(
                name.as_str(),
                "name" | "namespace" | "content" | "pi" | "doctype" | "directives" | "merge"
            ) {
                return Err(alloc::format!("fact '@{name}' is read-only"));
            }
            let norm_val =
                if is_repeated_fact(&name) && matches!(val.tag(), VT::StrInline | VT::StrSpan) {
                    store.alloc_array(vec![val])
                } else {
                    val
                };
            if let Some(pos) = facts.iter().position(|(k, _)| k == &name) {
                facts[pos].1 = norm_val;
            } else {
                facts.push((name, norm_val));
            }
        }
    }
    Ok(store.alloc_annotated(FactOverlay {
        inner,
        facts,
        attrs,
    }))
}

/// Evaluates semantic fact `.@fact` or XML attribute `.&attr` step on a `TreeNode` or `Annotated` handle.
pub(crate) fn eval_fact_step(
    target: VH,
    name: &str,
    is_attr: bool,
    sq_mode: bool,
    store: &mut VmStore<'_>,
) -> Result<VH, String> {
    let missing = if sq_mode { VH::ABSENT } else { VH::NULL };
    let cname = if is_attr {
        name
    } else {
        canonical_fact_name(name)
    };

    if target.tag() == VT::Annotated
        && let Some(slot) = target.arena_slot()
        && let Some(ASK::Annotated(ov)) = store.arena.slot(slot).map(|s| &s.kind)
    {
        let inner = ov.inner;
        let hit = if is_attr {
            ov.attrs.iter().find(|(k, _)| k == cname).map(|(_, v)| *v)
        } else {
            ov.facts.iter().find(|(k, _)| k == cname).map(|(_, v)| *v)
        };
        if let Some(v) = hit {
            return Ok(v);
        }
        return eval_fact_step(inner, name, is_attr, sq_mode, store);
    }

    let empty_or_missing = |store: &mut VmStore<'_>| {
        if sq_mode && !is_attr && is_repeated_fact(cname) {
            store.alloc_array(Vec::new())
        } else {
            missing
        }
    };

    let Some((tid, nidx)) = target.as_tree_node() else {
        if !is_attr
            && !matches!(
                cname,
                "comment"
                    | "comment_inline"
                    | "comment_foot"
                    | "tag"
                    | "tag_number"
                    | "anchor"
                    | "alias"
                    | "style"
                    | "template_syntax"
                    | "name"
                    | "namespace"
                    | "content"
                    | "attrs"
                    | "formula"
                    | "link"
                    | "doctype"
                    | "pi"
                    | "directives"
                    | "merge"
                    | "cdata"
            )
        {
            return Err(alloc::format!("unknown fact .@{name}"));
        }
        return Ok(empty_or_missing(store));
    };
    let Some(att) = store.clone_attached_tape(tid) else {
        return Ok(empty_or_missing(store));
    };
    let (tape, nodes) = (att.as_tape(), att.as_tape().nodes());
    if nodes.get(nidx as usize).is_none() {
        return Ok(empty_or_missing(store));
    }

    if is_attr {
        let Some((tag_idx, end)) = element_range(nodes, nidx as usize) else {
            return Ok(missing);
        };
        let (mut cur, mut tmp) = (tag_idx + 1, Vec::new());
        while cur + 1 < end && nodes[cur + 1].kind() == Some(NK::Attr) {
            if tape_key_bytes(tape, nodes[cur], &mut tmp) == name.as_bytes() {
                return Ok(alloc_tape_str(tape, nodes[cur + 1], store));
            }
            cur += 2;
        }
        return Ok(missing);
    }

    let facts = store.tape_facts(tid);
    match cname {
        "name" => Ok(element_range(nodes, nidx as usize)
            .and_then(|(t, _)| nodes.get(t).copied())
            .map_or(missing, |tn| alloc_tape_str(tape, tn, store))),
        "attrs" => {
            let Some((tag_idx, end)) = element_range(nodes, nidx as usize) else {
                return Ok(empty_or_missing(store));
            };
            let (mut cur, mut entries) = (tag_idx + 1, Vec::new());
            if sq_mode {
                let mut list = Vec::new();
                while cur + 1 < end && nodes[cur + 1].kind() == Some(NK::Attr) {
                    let kn = store.alloc_owned_str(b"name");
                    let kv = store.alloc_owned_str(b"value");
                    let an = alloc_tape_str(tape, nodes[cur], store);
                    let av = alloc_tape_str(tape, nodes[cur + 1], store);
                    list.push(store.alloc_object(vec![(kn, an), (kv, av)]));
                    cur += 2;
                }
                return Ok(store.alloc_array(list));
            }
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
                return Ok(missing);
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
            Ok(missing)
        }
        "comment" | "comment_inline" | "comment_foot" => {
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
                empty_or_missing(store)
            } else {
                let hs = items.iter().map(|b| store.alloc_owned_str(b)).collect();
                store.alloc_array(hs)
            })
        }
        "tag" | "anchor" | "alias" | "doctype" | "cdata" | "style" | "pi" | "tag_number"
        | "template_syntax" | "formula" | "link" | "directives" | "merge" => {
            if let Some(f) = facts {
                for ent in f.entries().iter().filter(|e| e.node == nidx) {
                    match (cname, ent.kind) {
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
            Ok(empty_or_missing(store))
        }
        _ => Err(alloc::format!("unknown fact .@{name}")),
    }
}
