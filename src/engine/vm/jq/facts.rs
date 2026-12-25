//! Semantic `.@fact` and `.&attr` step evaluation over attached [`TreeTape`]s and [`TreeFacts`].

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::model::facts::{FactKind, FactSpan, FactStyle, NamespaceTable};
use crate::model::{Node, NodeKind as NK, NodeRole, TreeTape};

use super::super::store::{VmStore, tape_key_bytes};
use super::super::value::{ArenaSlotKind as ASK, FactOverlay, ValueHandle as VH, ValueTag as VT};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CommentPlacement {
    Head,
    Inline,
    Foot,
}

fn is_only_ws_and_comments(bytes: &[u8]) -> bool {
    let mut i = usize::from(bytes.starts_with(&[0xEF, 0xBB, 0xBF])) * 3;
    let n = bytes.len();
    while i < n {
        match bytes[i] {
            b' ' | b'\t' | b'\r' | b'\n' => i += 1,
            b'#' | b';' | b'!' => {
                while i < n && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            b'/' if bytes.get(i + 1) == Some(&b'/') => {
                i += 2;
                while i < n && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            b'/' if bytes.get(i + 1) == Some(&b'*') => {
                i += 2;
                let Some(end) = bytes[i..].windows(2).position(|w| w == b"*/") else {
                    return true;
                };
                i += end + 2;
            }
            b'-' if bytes.get(i + 1) == Some(&b'-') => {
                i += 2;
                if bytes.get(i) == Some(&b'[') {
                    let mut eq = 0usize;
                    while bytes.get(i + 1 + eq) == Some(&b'=') {
                        eq += 1;
                    }
                    if bytes.get(i + 1 + eq) == Some(&b'[') {
                        i += 2 + eq;
                        let mut found = false;
                        while i < n {
                            if bytes[i] == b']'
                                && i + 1 + eq < n
                                && bytes[i + 1..i + 1 + eq].iter().all(|&c| c == b'=')
                                && bytes[i + 1 + eq] == b']'
                            {
                                i += 2 + eq;
                                found = true;
                                break;
                            }
                            i += 1;
                        }
                        if !found {
                            return true;
                        }
                        continue;
                    }
                }
                while i < n && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            b'<' if bytes[i..].starts_with(b"<!--") => {
                i += 4;
                let Some(end) = bytes[i..].windows(3).position(|w| w == b"-->") else {
                    return true;
                };
                i += end + 3;
            }
            _ => return false,
        }
    }
    true
}

fn classify_fact_comment(
    src: &[u8],
    nodes: &[Node],
    nidx: usize,
    sp: FactSpan,
) -> CommentPlacement {
    if sp.in_arena || src.is_empty() {
        return CommentPlacement::Head;
    }
    let c_off = (sp.offset as usize).min(src.len());
    let c_end = c_off.saturating_add(sp.len as usize).min(src.len());
    let line_start = src[..c_off]
        .iter()
        .rposition(|&b| b == b'\n')
        .map_or(0, |p| p + 1);
    if src[line_start..c_off]
        .iter()
        .any(|&b| !matches!(b, b' ' | b'\t' | b'\r'))
    {
        return CommentPlacement::Inline;
    }
    if nidx == 0 {
        if is_only_ws_and_comments(&src[c_end..]) && !is_only_ws_and_comments(&src[..line_start]) {
            return CommentPlacement::Foot;
        }
        return CommentPlacement::Head;
    }
    if let Some(&node) = nodes.get(nidx)
        && !matches!(
            node.kind(),
            Some(NK::Int | NK::Uint | NK::Float | NK::Date32 | NK::Timestamp64 | NK::Decimal64)
        )
        && node.lo() > 0
        && c_off > node.lo() as usize
    {
        return CommentPlacement::Foot;
    }
    CommentPlacement::Head
}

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
fn markup_content_range(tape: &TreeTape<'_>, nidx: usize) -> Option<(usize, usize)> {
    let nodes = tape.nodes();
    let &node = nodes.get(nidx)?;
    let end = nidx
        .saturating_add(node.n().max(1) as usize)
        .min(nodes.len());
    match node.kind() {
        Some(NK::Document) => Some((nidx + 1, end)),
        Some(NK::Element) => Some((tape.first_content(nidx as u32).min(end), end)),
        _ => None,
    }
}

#[inline]
fn alloc_tape_str(tape: &TreeTape<'_>, node: Node, store: &mut VmStore<'_>) -> VH {
    let b = tape_key_bytes(tape, node, &mut Vec::new()).to_vec();
    store.alloc_owned_str(&b)
}

#[inline]
pub(crate) fn canonical_fact_name(raw: &str) -> &str {
    match raw.strip_prefix('@').unwrap_or(raw) {
        "comment_head" | "head_comment" => "comment",
        "inline_comment" => "comment_inline",
        "foot_comment" | "footer_comment" => "comment_foot",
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

const READONLY_FACTS: &[&str] = &[
    "name",
    "namespace",
    "content",
    "pi",
    "doctype",
    "directives",
    "merge",
    "tag_number",
    "template_syntax",
    "ext_type",
    "ext_data",
    "msgpack_ext",
    "raw_bigint",
    "raw_decimal",
    "raw_numeric",
];
const ALL_FACTS: &[&str] = &[
    "comment",
    "comment_inline",
    "comment_foot",
    "tag",
    "tag_number",
    "anchor",
    "alias",
    "style",
    "template_syntax",
    "name",
    "namespace",
    "content",
    "attrs",
    "formula",
    "link",
    "doctype",
    "pi",
    "directives",
    "merge",
    "cdata",
    "ext_type",
    "ext_data",
    "msgpack_ext",
    "raw_bigint",
    "raw_decimal",
    "raw_numeric",
];

fn upsert_fact(list: &mut Vec<(String, VH)>, name: String, val: VH) {
    if let Some(p) = list.iter().position(|(k, _)| k == &name) {
        list[p].1 = val;
    } else {
        list.push((name, val));
    }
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
        && let Some(ASK::Annotated(ov)) = base
            .arena_slot()
            .and_then(|s| store.arena.slot(s))
            .map(|s| &s.kind)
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
            upsert_fact(
                &mut attrs,
                String::from(raw_name.strip_prefix('&').unwrap_or(&raw_name)),
                val,
            );
        } else {
            let name = String::from(canonical_fact_name(&raw_name));
            if READONLY_FACTS.contains(&name.as_str()) {
                return Err(alloc::format!("fact '@{name}' is read-only"));
            }
            let nv = if is_repeated_fact(&name) && matches!(val.tag(), VT::StrInline | VT::StrSpan)
            {
                store.alloc_array(vec![val])
            } else {
                val
            };
            upsert_fact(&mut facts, name, nv);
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
        if !is_attr && !ALL_FACTS.contains(&cname) {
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
            let (mut cur, mut pairs) = (tag_idx + 1, Vec::new());
            while cur + 1 < end && nodes[cur + 1].kind() == Some(NK::Attr) {
                pairs.push((
                    alloc_tape_str(tape, nodes[cur], store),
                    alloc_tape_str(tape, nodes[cur + 1], store),
                ));
                cur += 2;
            }
            Ok(if sq_mode {
                let list = pairs
                    .into_iter()
                    .map(|(an, av)| {
                        let (kn, kv) = (
                            store.alloc_owned_str(b"name"),
                            store.alloc_owned_str(b"value"),
                        );
                        store.alloc_object(vec![(kn, an), (kv, av)])
                    })
                    .collect();
                store.alloc_array(list)
            } else {
                store.alloc_object(pairs)
            })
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
            let want = match cname {
                "comment" => CommentPlacement::Head,
                "comment_inline" => CommentPlacement::Inline,
                _ => CommentPlacement::Foot,
            };
            let mut items: Vec<Vec<u8>> = Vec::new();
            let mut tmp = Vec::new();
            let self_kind = nodes[nidx as usize].kind();
            if self_kind == Some(NK::Comment) {
                if want == CommentPlacement::Head {
                    items.push(tape_key_bytes(tape, nodes[nidx as usize], &mut tmp).to_vec());
                }
            } else {
                if want == CommentPlacement::Head
                    && let Some((mut cur, end)) = markup_content_range(tape, nidx as usize)
                {
                    while cur < end {
                        let ch = nodes[cur];
                        if ch.kind() == Some(NK::Comment) {
                            items.push(tape_key_bytes(tape, ch, &mut tmp).to_vec());
                            cur += 1;
                        } else if ch.kind() == Some(NK::String)
                            && ch.role() == Some(NodeRole::Key)
                            && cur + 1 < end
                            && nodes[cur + 1].kind() == Some(NK::Pi)
                        {
                            cur += 2;
                        } else {
                            cur = tape.next_sibling(cur);
                        }
                    }
                }
                if let Some(f) = facts {
                    let key_owner = (nidx > 0
                        && nodes[nidx as usize - 1].role() == Some(NodeRole::Key)
                        && !matches!(self_kind, Some(NK::Attr | NK::Pi))
                        && nodes
                            .get((nidx as usize).wrapping_sub(2))
                            .is_none_or(|p| p.kind() != Some(NK::Element)))
                    .then(|| nidx - 1);
                    let src = tape.src();
                    for owner in key_owner.into_iter().chain(core::iter::once(nidx)) {
                        for e in f.entries().iter().filter(|e| e.node == owner) {
                            if let FactKind::Comment(sp) = e.kind
                                && classify_fact_comment(src, nodes, nidx as usize, sp) == want
                                && let Some(b) = sp.resolve(src, f.arena())
                            {
                                items.push(b.to_vec());
                            }
                        }
                    }
                }
            }
            Ok(if items.is_empty() {
                empty_or_missing(store)
            } else {
                let hs = items.iter().map(|b| store.alloc_owned_str(b)).collect();
                store.alloc_array(hs)
            })
        }
        "pi" => {
            let mut pis: Vec<VH> = Vec::new();
            let push_pi = |target: Option<Node>, data: Node, store: &mut VmStore<'_>| {
                let kt = store.alloc_owned_str(b"target");
                let kd = store.alloc_owned_str(b"data");
                let tv = match target {
                    Some(tn) => alloc_tape_str(tape, tn, store),
                    None => store.alloc_owned_str(b""),
                };
                let dv = alloc_tape_str(tape, data, store);
                store.alloc_object(vec![(kt, tv), (kd, dv)])
            };
            if nodes[nidx as usize].kind() == Some(NK::Pi) {
                let target = (nidx > 0 && nodes[nidx as usize - 1].role() == Some(NodeRole::Key))
                    .then(|| nodes[nidx as usize - 1]);
                pis.push(push_pi(target, nodes[nidx as usize], store));
            } else if let Some((mut cur, end)) = markup_content_range(tape, nidx as usize) {
                while cur < end {
                    let ch = nodes[cur];
                    if ch.kind() == Some(NK::String)
                        && ch.role() == Some(NodeRole::Key)
                        && cur + 1 < end
                        && nodes[cur + 1].kind() == Some(NK::Pi)
                    {
                        pis.push(push_pi(Some(ch), nodes[cur + 1], store));
                        cur += 2;
                    } else if ch.kind() == Some(NK::Pi) {
                        pis.push(push_pi(None, ch, store));
                        cur += 1;
                    } else {
                        cur = tape.next_sibling(cur);
                    }
                }
            }
            Ok(if pis.is_empty() {
                empty_or_missing(store)
            } else {
                store.alloc_array(pis)
            })
        }
        "tag" | "anchor" | "alias" | "doctype" | "cdata" | "style" | "tag_number"
        | "template_syntax" | "formula" | "link" | "directives" | "merge" | "ext_type"
        | "ext_data" | "msgpack_ext" | "raw_bigint" | "raw_decimal" | "raw_numeric" => {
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
                        (
                            "template_syntax",
                            FactKind::Style(st @ (FactStyle::RawExpr | FactStyle::Template)),
                        ) => {
                            return Ok(store.alloc_owned_str(st.as_str().as_bytes()));
                        }
                        ("tag_number", FactKind::CborTag(tag)) => {
                            return Ok(
                                i64::try_from(tag).map_or_else(|_| VH::from_u64(tag), VH::from_i64)
                            );
                        }
                        ("ext_type", FactKind::MsgPackExt { ext_type, .. }) => {
                            return Ok(VH::from_i64(i64::from(ext_type)));
                        }
                        ("ext_data", FactKind::MsgPackExt { data, .. }) => {
                            if let Some(b) = data.resolve(tape.src(), f.arena()) {
                                let owned = b.to_vec();
                                return Ok(store.alloc_owned_bytes(&owned));
                            }
                        }
                        ("msgpack_ext", FactKind::MsgPackExt { ext_type, data }) => {
                            if let Some(b) = data.resolve(tape.src(), f.arena()) {
                                let owned = b.to_vec();
                                let kt = store.alloc_owned_str(b"type");
                                let kd = store.alloc_owned_str(b"data");
                                let dv = store.alloc_owned_bytes(&owned);
                                return Ok(store.alloc_object(vec![
                                    (kt, VH::from_i64(i64::from(ext_type))),
                                    (kd, dv),
                                ]));
                            }
                        }
                        ("raw_bigint", FactKind::RawBigInt(sp))
                        | ("raw_decimal", FactKind::RawDecimal(sp))
                        | ("raw_numeric", FactKind::RawBigInt(sp) | FactKind::RawDecimal(sp)) => {
                            if let Some(b) = sp.resolve(tape.src(), f.arena()) {
                                let owned = b.to_vec();
                                return Ok(store.alloc_owned_bytes(&owned));
                            }
                        }
                        _ => {}
                    }
                }
            }
            if cname == "doctype"
                && let Some((mut cur, end)) = markup_content_range(tape, nidx as usize)
            {
                while cur < end {
                    if nodes[cur].kind() == Some(NK::Doctype) {
                        return Ok(alloc_tape_str(tape, nodes[cur], store));
                    }
                    cur = tape.next_sibling(cur);
                }
            }
            Ok(empty_or_missing(store))
        }
        _ => Err(alloc::format!("unknown fact .@{name}")),
    }
}
