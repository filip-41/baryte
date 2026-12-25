//! XML attribute, namespace, processing instruction, and 4-zone comment fact mutations.

#![forbid(unsafe_code)]

use alloc::{format, string::String, vec, vec::Vec};

use super::build::{
    build_xml_pi, ensure_open_tag_newline, expand_if_self_closing, set_or_insert_attr_on_tag,
};
use super::format::has_text_or_cdata;
use super::layout::{XmlAttrList, XmlElement};
use super::ns::{
    effective_scope_at, extract_element_attrs, validate_ns_decl_bytes,
    validate_subtree_namespaces_override, validate_tag_with_attrs,
};
use super::{
    attr_name_bytes, attr_raw_value_bytes, decode_xml_attr, detect_child_indent, element_attrs,
    element_close_tag, element_depth, element_tag_name, is_valid_qname, is_xml_char, is_xml_ws,
    resolve_element_node, split_pi_token, validate_xml_pi,
};
use crate::model::cst::driver::{FactSelector as FS, ValueSpec as VS};
use crate::model::cst::editor::BatchEditor;
use crate::model::cst::helpers::{detect_newline_with_ancestors, push_indent_trivia};
use crate::model::cst::layout::EditError as EE;
use crate::model::cst::tree::{
    ChildId, CstTree, NodeId, TokenId, TriviaKind as TrK, TriviaPiece, node_flags as NF,
};
use crate::model::cst::trivia::{
    CommentEditor, CommentStyle, is_multiline_interior, leading_indent_bytes,
};
use crate::model::cst::{SyntaxKind as SK, TokenKind as TK};
use crate::model::facts::NamespaceTable;

fn parent_xml_space_preserve(tree: &CstTree, elem: NodeId) -> bool {
    let p = tree.parent_of(elem);
    !p.is_none() && XmlElement::has_xml_space_preserve(tree, p)
}

fn xml_space_for_val(tree: &CstTree, elem: NodeId, val: &[u8]) -> bool {
    match val {
        b"preserve" => true,
        b"default" => false,
        _ => parent_xml_space_preserve(tree, elem),
    }
}

fn attr_owner_and_name(tree: &CstTree, attr_nid: NodeId) -> Result<(NodeId, String), EE> {
    let tag_nid = tree.parent_of(attr_nid);
    let elem = tree.parent_of(tag_nid);
    if tag_nid.is_none() || elem.is_none() {
        return Err(EE::InvalidTarget);
    }
    let name = core::str::from_utf8(attr_name_bytes(tree, attr_nid).ok_or(EE::InvalidTarget)?)
        .map_err(|_| EE::InvalidTarget)?;
    Ok((elem, String::from(name)))
}

fn find_pi_child(
    tree: &CstTree,
    container: NodeId,
    pi_target: &str,
) -> Option<(usize, NodeId, TokenId)> {
    tree.children_of(container)
        .iter()
        .enumerate()
        .find_map(|(idx, &c)| {
            let pi_nid = c.as_node().filter(|&n| tree.is_kind(n, SK::XML_PI))?;
            let tid = tree
                .first_token(pi_nid)
                .filter(|&t| tree.is_tok_kind(t, TK::PI))?;
            split_pi_token(tree.token_bytes(tid))
                .is_some_and(|(t, _)| t == pi_target.as_bytes())
                .then_some((idx, pi_nid, tid))
        })
}

fn parent_is_mixed(tree: &CstTree, nid: NodeId) -> bool {
    let p = tree.parent_of(nid);
    !p.is_none()
        && tree.is_kind(p, SK::XML_ELEMENT)
        && (has_text_or_cdata(tree, p) || XmlElement::has_xml_space_preserve(tree, p))
}

fn mutate_mixed_comment(
    tree: &mut CstTree,
    owner: NodeId,
    tok: TokenId,
    is_lead: bool,
    body: Option<&str>,
) -> Result<(), EE> {
    let old = if is_lead {
        tree.leading_trivia(tok)
    } else {
        tree.trailing_trivia(tok)
    }
    .to_vec();
    BatchEditor::run(tree, |ed| {
        let mut v: Vec<TriviaPiece> = old.into_iter().filter(|p| !p.kind().is_comment()).collect();
        if let Some(text) = body {
            let piece = make_xml_comment_piece(ed, text)?;
            if is_lead {
                v.push(piece);
            } else {
                v.insert(0, piece);
            }
        }
        if is_lead {
            ed.set_lead(owner, tok, v);
        } else {
            ed.set_trail(owner, tok, v);
        }
        Ok(())
    })
}

/// Propagates [`NF::XML_SPACE_PRESERVE`] from `root` to descendants, stopping at overrides,
/// and returns every element whose flag actually flipped.
pub(crate) fn propagate_xml_space_preserve(
    ed: &mut BatchEditor<'_>,
    root: NodeId,
    preserve: bool,
) -> Vec<NodeId> {
    let (mut changed, mut stack) = (Vec::new(), vec![root]);
    while let Some(elem) = stack.pop() {
        let Some(node) = ed.tree().node(elem) else {
            continue;
        };
        if node.syntax_kind() != SK::XML_ELEMENT
            || (elem != root && XmlElement::explicit_xml_space(ed.tree(), elem).is_some())
        {
            continue;
        }
        let fl = if preserve {
            node.flags | NF::XML_SPACE_PRESERVE
        } else {
            node.flags & !NF::XML_SPACE_PRESERVE
        };
        if fl != node.flags {
            ed.set_node_kind_flags(elem, SK::XML_ELEMENT, fl);
            changed.push(elem);
        }
        stack.extend(XmlElement::child_elements(ed.tree(), elem).map(|(_, c)| c));
    }
    changed
}

fn push_ws_bytes_as_trivia(
    ed: &mut BatchEditor<'_>,
    bytes: &[u8],
    out: &mut Vec<TriviaPiece>,
) -> Result<(), EE> {
    let mut i = 0;
    while i < bytes.len() {
        let s = i;
        let kind = match bytes[i] {
            b'\r' => {
                i += 1 + usize::from(bytes.get(i + 1) == Some(&b'\n'));
                TrK::Newline
            }
            b'\n' => {
                i += 1;
                TrK::Newline
            }
            b'\t' => {
                while bytes.get(i) == Some(&b'\t') {
                    i += 1;
                }
                TrK::Tab
            }
            _ => {
                while i < bytes.len() && !matches!(bytes[i], b'\r' | b'\n' | b'\t') {
                    i += 1;
                }
                TrK::Space
            }
        };
        out.push(ed.make_synth_trivia(kind, &bytes[s..i])?);
    }
    Ok(())
}

fn flush_ws_text(
    ed: &mut BatchEditor<'_>,
    ws: &mut Vec<u8>,
    comments: &mut Vec<TriviaPiece>,
    out: &mut Vec<ChildId>,
) -> Result<(), EE> {
    if !ws.is_empty() {
        let lead = core::mem::take(comments);
        let tok = ed.synth_tok(TK::TEXT, 0, ws, &lead, &[])?;
        out.push(ed.synth_node(SK::XML_TEXT, 0, 0, &[tok])?);
        ws.clear();
    }
    Ok(())
}

fn feed_interior_trivia(
    ed: &mut BatchEditor<'_>,
    pieces: &[TriviaPiece],
    ws: &mut Vec<u8>,
    comments: &mut Vec<TriviaPiece>,
    out: &mut Vec<ChildId>,
) -> Result<(), EE> {
    for &p in pieces {
        if p.kind().is_comment() {
            flush_ws_text(ed, ws, comments, out)?;
            comments.push(p);
        } else {
            ws.extend_from_slice(ed.tree().trivia_bytes(p));
        }
    }
    Ok(())
}

fn sync_xml_space_elements(tree: &mut CstTree, elems: &[NodeId], preserve: bool) -> Result<(), EE> {
    for &elem in elems {
        let kids: Vec<ChildId> = tree.children_of(elem).to_vec();
        if kids.len() < 2 {
            continue;
        }
        let open_tag = kids[0].as_node().ok_or(EE::InvalidTarget)?;
        let close_tag = kids[kids.len() - 1].as_node().ok_or(EE::InvalidTarget)?;
        let interior = &kids[1..kids.len() - 1];

        BatchEditor::run(tree, |ed| {
            if preserve {
                let (mut new_int, mut ws, mut comments) = (
                    Vec::with_capacity(interior.len() + 2),
                    Vec::new(),
                    Vec::new(),
                );
                if let Some((owner, tok)) = ed.tree().last_token_with_owner(open_tag) {
                    let tr = ed.tree().trailing_trivia(tok).to_vec();
                    if !tr.is_empty() {
                        ed.set_trail(owner, tok, Vec::new());
                        feed_interior_trivia(ed, &tr, &mut ws, &mut comments, &mut new_int)?;
                    }
                }
                for &cid in interior {
                    let nid = cid.as_node().ok_or(EE::InvalidTarget)?;
                    let (first, last) = (
                        ed.tree().first_token_with_owner(nid),
                        ed.tree().last_token_with_owner(nid),
                    );
                    let lead_orig =
                        first.map_or_else(Vec::new, |(_, t)| ed.tree().leading_trivia(t).to_vec());
                    let trail_orig =
                        last.map_or_else(Vec::new, |(_, t)| ed.tree().trailing_trivia(t).to_vec());
                    feed_interior_trivia(ed, &lead_orig, &mut ws, &mut comments, &mut new_int)?;
                    if ed.tree().is_kind(nid, SK::XML_TEXT)
                        && let Some((fo, ft)) = first
                    {
                        if !ws.is_empty() {
                            let mut merged = core::mem::take(&mut ws);
                            merged.extend_from_slice(ed.tree().token_bytes(ft));
                            ed.replace_token_bytes_in(fo, ft, merged);
                        }
                    } else {
                        flush_ws_text(ed, &mut ws, &mut comments, &mut new_int)?;
                    }
                    let new_lead = core::mem::take(&mut comments);
                    if let Some((fo, ft)) = first
                        && new_lead != lead_orig
                    {
                        ed.set_lead(fo, ft, new_lead);
                    }
                    new_int.push(cid);
                    if let Some((lo, lt)) = last
                        && !trail_orig.is_empty()
                    {
                        ed.set_trail(lo, lt, Vec::new());
                        feed_interior_trivia(
                            ed,
                            &trail_orig,
                            &mut ws,
                            &mut comments,
                            &mut new_int,
                        )?;
                    }
                }
                if let Some((co, ct)) = ed.tree().first_token_with_owner(close_tag) {
                    let cl_orig = ed.tree().leading_trivia(ct).to_vec();
                    feed_interior_trivia(ed, &cl_orig, &mut ws, &mut comments, &mut new_int)?;
                    flush_ws_text(ed, &mut ws, &mut comments, &mut new_int)?;
                    if comments != cl_orig {
                        ed.set_lead(co, ct, comments);
                    }
                }
                ed.splice_children(elem, 1..kids.len() - 1, new_int);
            } else {
                let (mut new_int, mut carried, mut changed) =
                    (Vec::with_capacity(interior.len()), Vec::new(), false);
                for &cid in interior {
                    let nid = cid.as_node().ok_or(EE::InvalidTarget)?;
                    if ed.tree().is_kind(nid, SK::XML_TEXT)
                        && let Some(tok) = ed.tree().first_token(nid)
                        && ed.tree().token_bytes(tok).iter().all(|&b| is_xml_ws(b))
                    {
                        let (l, r, tr) = (
                            ed.tree().leading_trivia(tok).to_vec(),
                            ed.tree().token_bytes(tok).to_vec(),
                            ed.tree().trailing_trivia(tok).to_vec(),
                        );
                        carried.extend(l);
                        push_ws_bytes_as_trivia(ed, &r, &mut carried)?;
                        carried.extend(tr);
                        changed = true;
                        continue;
                    }
                    if !carried.is_empty()
                        && let Some((fo, ft)) = ed.tree().first_token_with_owner(nid)
                    {
                        let mut merged = core::mem::take(&mut carried);
                        merged.extend_from_slice(ed.tree().leading_trivia(ft));
                        ed.set_lead(fo, ft, merged);
                    }
                    new_int.push(cid);
                }
                if !carried.is_empty()
                    && let Some((co, ct)) = ed.tree().first_token_with_owner(close_tag)
                {
                    carried.extend_from_slice(ed.tree().leading_trivia(ct));
                    ed.set_lead(co, ct, carried);
                }
                if changed {
                    ed.splice_children(elem, 1..kids.len() - 1, new_int);
                }
            }
            Ok(())
        })?;
    }
    Ok(())
}

fn commit_with_xml_space(
    tree: &mut CstTree,
    elem: NodeId,
    new_preserve: Option<bool>,
    edit: impl FnOnce(&mut BatchEditor<'_>) -> Result<(), EE>,
) -> Result<(), EE> {
    let changed = BatchEditor::run(tree, |ed| {
        edit(ed)?;
        Ok(new_preserve.map(|p| (propagate_xml_space_preserve(ed, elem, p), p)))
    })?;
    if let Some((elems, preserve)) = changed {
        sync_xml_space_elements(tree, &elems, preserve)?;
    }
    Ok(())
}

fn dispatch_attr_node(tree: &mut CstTree, attr_nid: NodeId, val: Option<&str>) -> Result<(), EE> {
    let (elem, name) = attr_owner_and_name(tree, attr_nid)?;
    let cid = ChildId::node(elem)?;
    if let Some(decl_pfx) = NamespaceTable::xmlns_prefix(name.as_bytes()) {
        let pfx = String::from(core::str::from_utf8(decl_pfx).map_err(|_| EE::BadName)?);
        mutate_xml_ns_fact(tree, cid, &pfx, val)
    } else if let Some(v) = val {
        set_xml_attr_fact(tree, cid, &name, v)
    } else {
        delete_xml_attr_fact(tree, cid, &name)
    }
}

pub(crate) fn set_attr_node_value(
    tree: &mut CstTree,
    attr_nid: NodeId,
    value: &VS,
) -> Result<(), EE> {
    let val_str = match value {
        VS::String(s) => s.clone(),
        VS::Int(n) => format!("{n}"),
        VS::Bool(b) => String::from(if *b { "true" } else { "false" }),
        VS::Float(f) if f.is_finite() => format!("{f}"),
        _ => return Err(EE::UnspellableValue),
    };
    dispatch_attr_node(tree, attr_nid, Some(&val_str))
}

pub(crate) fn delete_attr_node(tree: &mut CstTree, attr_nid: NodeId) -> Result<(), EE> {
    dispatch_attr_node(tree, attr_nid, None)
}

pub(crate) fn rename_attr_node(
    tree: &mut CstTree,
    attr_nid: NodeId,
    new_name: &str,
) -> Result<(), EE> {
    if NamespaceTable::xmlns_prefix(new_name.as_bytes()).is_some() || new_name.starts_with("xmlns:")
    {
        return Err(EE::BadName);
    }
    let (elem, old_name) = attr_owner_and_name(tree, attr_nid)?;
    if NamespaceTable::xmlns_prefix(old_name.as_bytes()).is_some() {
        return Err(EE::InvalidTarget);
    }
    let (anc_scope, elem_tag) = (
        effective_scope_at(tree, elem, false)?,
        element_tag_name(tree, elem).ok_or(EE::InvalidTarget)?,
    );
    let (mut attrs, mut attr_val) = (Vec::new(), Vec::new());
    for a in element_attrs(tree, elem) {
        let av =
            decode_xml_attr(attr_raw_value_bytes(tree, a).ok_or(EE::InvalidTarget)?)?.into_owned();
        let an = if a == attr_nid {
            attr_val.clone_from(&av);
            new_name.as_bytes().to_vec()
        } else {
            attr_name_bytes(tree, a).ok_or(EE::InvalidTarget)?.to_vec()
        };
        attrs.push((an, av));
    }
    validate_tag_with_attrs(&anc_scope, elem_tag, &attrs).map_err(|_| EE::BadName)?;

    let name_tok = tree.first_token(attr_nid).ok_or(EE::InvalidTarget)?;
    let new_preserve = if new_name == "xml:space" {
        Some(xml_space_for_val(tree, elem, &attr_val))
    } else if old_name == "xml:space" {
        Some(parent_xml_space_preserve(tree, elem))
    } else {
        None
    };
    commit_with_xml_space(tree, elem, new_preserve, |ed| {
        ed.replace_token_bytes_in(attr_nid, name_tok, new_name.as_bytes().to_vec());
        Ok(())
    })
}

pub(crate) fn set_xml_attr_fact(
    tree: &mut CstTree,
    target: ChildId,
    name: &str,
    value: &str,
) -> Result<(), EE> {
    if !is_valid_qname(name)
        || NamespaceTable::xmlns_prefix(name.as_bytes()).is_some()
        || name.starts_with("xmlns:")
    {
        return Err(EE::BadName);
    }
    if !value.chars().all(is_xml_char) {
        return Err(EE::UnspellableValue);
    }
    let elem = resolve_element_node(tree, target)?;
    let tag_nid = XmlElement::tag_node(tree, elem).ok_or(EE::InvalidTarget)?;
    let (anc_scope, elem_tag) = (
        effective_scope_at(tree, elem, false)?,
        element_tag_name(tree, elem).ok_or(EE::InvalidTarget)?,
    );
    let mut attrs = extract_element_attrs(tree, elem)?;
    if let Some(slot) = attrs
        .iter_mut()
        .find(|(n, _)| n.as_slice() == name.as_bytes())
    {
        slot.1 = value.as_bytes().to_vec();
    } else {
        attrs.push((name.as_bytes().to_vec(), value.as_bytes().to_vec()));
    }
    validate_tag_with_attrs(&anc_scope, elem_tag, &attrs).map_err(|_| EE::BadName)?;

    let new_preserve =
        (name == "xml:space").then(|| xml_space_for_val(tree, elem, value.as_bytes()));
    commit_with_xml_space(tree, elem, new_preserve, |ed| {
        set_or_insert_attr_on_tag(ed, tag_nid, name.as_bytes(), value)
    })
}

pub(crate) fn delete_xml_attr_fact(
    tree: &mut CstTree,
    target: ChildId,
    name: &str,
) -> Result<(), EE> {
    if NamespaceTable::xmlns_prefix(name.as_bytes()).is_some() {
        return Err(EE::BadName);
    }
    let elem = resolve_element_node(tree, target)?;
    let tag_nid = XmlElement::tag_node(tree, elem).ok_or(EE::InvalidTarget)?;
    let (idx, _) = XmlAttrList::find_attr(tree, tag_nid, name.as_bytes()).ok_or(EE::NotFound)?;
    let new_preserve = (name == "xml:space").then(|| parent_xml_space_preserve(tree, elem));
    commit_with_xml_space(tree, elem, new_preserve, |ed| {
        XmlAttrList::delete_attr(ed, tag_nid, idx)
    })
}

pub(crate) fn mutate_xml_ns_fact(
    tree: &mut CstTree,
    target: ChildId,
    prefix: &str,
    uri: Option<&str>,
) -> Result<(), EE> {
    if let Some(u) = uri {
        validate_ns_decl_bytes(prefix.as_bytes(), u.as_bytes()).map_err(|e| match e {
            EE::UnspellableValue => EE::UnspellableValue,
            _ => EE::BadName,
        })?;
    }
    let elem = resolve_element_node(tree, target)?;
    let tag_nid = XmlElement::tag_node(tree, elem).ok_or(EE::InvalidTarget)?;
    let attr_name = if prefix.is_empty() {
        String::from("xmlns")
    } else {
        format!("xmlns:{prefix}")
    };
    let del_idx = uri
        .is_none()
        .then(|| {
            XmlAttrList::find_attr(tree, tag_nid, attr_name.as_bytes())
                .ok_or(EE::NotFound)
                .map(|(i, _)| i)
        })
        .transpose()?;
    let anc_scope = effective_scope_at(tree, elem, false)?;
    validate_subtree_namespaces_override(
        tree,
        elem,
        &anc_scope,
        element_depth(tree, elem),
        Some((attr_name.as_bytes(), uri.map(str::as_bytes))),
    )
    .map_err(|_| {
        if uri.is_some() {
            EE::BadName
        } else {
            EE::InvalidTarget
        }
    })?;
    BatchEditor::run(tree, |ed| {
        if let Some(u) = uri {
            set_or_insert_attr_on_tag(ed, tag_nid, attr_name.as_bytes(), u)?;
        } else if let Some(idx) = del_idx {
            XmlAttrList::delete_attr(ed, tag_nid, idx)?;
        }
        Ok(())
    })
}

fn resolve_doc_or_element(tree: &CstTree, target: ChildId) -> Result<(NodeId, SK), EE> {
    match target
        .as_node()
        .filter(|&n| tree.is_kind(n, SK::XML_DOCUMENT))
    {
        Some(nid) => Ok((nid, SK::XML_DOCUMENT)),
        None => Ok((resolve_element_node(tree, target)?, SK::XML_ELEMENT)),
    }
}

pub(crate) fn set_xml_pi_fact(
    tree: &mut CstTree,
    target: ChildId,
    pi_target: &str,
    data: &str,
) -> Result<(), EE> {
    validate_xml_pi(pi_target, data)?;
    let (container, kind) = resolve_doc_or_element(tree, target)?;
    if let Some((_, pi_nid, tid)) = find_pi_child(tree, container, pi_target) {
        let raw = if data.is_empty() {
            format!("<?{pi_target}?>")
        } else {
            format!("<?{pi_target} {data}?>")
        };
        return BatchEditor::run(tree, |ed| {
            ed.replace_token_bytes_in(pi_nid, tid, raw.into_bytes());
            Ok(())
        });
    }

    let nl = detect_newline_with_ancestors(tree, container);
    if kind == SK::XML_DOCUMENT {
        let insert_idx = tree
            .children_of(container)
            .iter()
            .position(|c| {
                c.as_node()
                    .is_some_and(|n| tree.is_kind(n, SK::XML_ELEMENT))
            })
            .unwrap_or(0);
        let bom_xfer = (insert_idx == 0)
            .then(|| {
                let (owner, tok) = tree
                    .child_node(container, 0)
                    .and_then(|n| tree.first_token_with_owner(n))?;
                let lead = tree.leading_trivia(tok);
                let bom = lead.first().copied().filter(|p| p.kind() == TrK::Other)?;
                Some((owner, tok, bom, lead[1..].to_vec()))
            })
            .flatten();
        return BatchEditor::run(tree, |ed| {
            let mut lead = Vec::new();
            if let Some((owner, tok, bom, rest)) = bom_xfer {
                ed.set_lead(owner, tok, rest);
                lead.push(bom);
            }
            let trail = vec![ed.nl(nl)?];
            let pi = build_xml_pi(ed, pi_target, data, &lead, &trail)?;
            ed.insert_child(container, insert_idx, ChildId::node(pi)?);
            Ok(())
        });
    }
    let ml = !XmlElement::has_xml_space_preserve(tree, container)
        && !has_text_or_cdata(tree, container)
        && (is_multiline_interior(tree, container) || XmlElement::is_self_closing(tree, container));
    let c_ind = if ml {
        detect_child_indent(tree, container)
    } else {
        Vec::new()
    };
    expand_if_self_closing(tree, container, ml)?;
    BatchEditor::run(tree, |ed| {
        let (mut lead, mut trail) = (Vec::new(), Vec::new());
        ensure_open_tag_newline(ed, container, ml, nl)?;
        if ml {
            push_indent_trivia(ed, &c_ind, &mut lead)?;
            trail.push(ed.nl(nl)?);
        }
        let pi = build_xml_pi(ed, pi_target, data, &lead, &trail)?;
        ed.insert_child(container, 1, ChildId::node(pi)?);
        Ok(())
    })
}

pub(crate) fn delete_xml_pi_fact(
    tree: &mut CstTree,
    target: ChildId,
    pi_target: &str,
) -> Result<(), EE> {
    let (container, kind) = resolve_doc_or_element(tree, target)?;
    let (pos, _, _) = find_pi_child(tree, container, pi_target).ok_or(EE::NotFound)?;
    let bom_xfer = (kind == SK::XML_DOCUMENT && pos == 0)
        .then(|| {
            let bom = tree
                .child_node(container, 0)
                .and_then(|n| tree.first_token(n))
                .and_then(|t| tree.leading_trivia(t).first().copied())
                .filter(|p| p.kind() == TrK::Other)?;
            let next = tree
                .child_node(container, 1)
                .and_then(|n| tree.first_token_with_owner(n))?;
            Some((bom, next))
        })
        .flatten();
    BatchEditor::run(tree, |ed| {
        if let Some((bom, (no, nt))) = bom_xfer {
            let mut combined = vec![bom];
            combined.extend_from_slice(ed.tree().leading_trivia(nt));
            ed.set_lead(no, nt, combined);
        }
        ed.remove_child(container, pos);
        Ok(())
    })
}

pub(crate) fn make_xml_comment_piece(
    ed: &mut BatchEditor<'_>,
    body: &str,
) -> Result<TriviaPiece, EE> {
    CommentEditor::make_piece(ed, CommentStyle::XML_BLOCK, body, true)
}

pub(crate) fn mutate_xml_comment(
    tree: &mut CstTree,
    cid: ChildId,
    sel: FS,
    body: Option<&str>,
) -> Result<(), EE> {
    match sel {
        FS::HeadComment => {
            let target_nid = resolve_element_node(tree, cid).or_else(|_| {
                let doc = cid
                    .as_node()
                    .filter(|&n| tree.is_kind(n, SK::XML_DOCUMENT))
                    .ok_or(EE::InvalidTarget)?;
                let has_decl = tree.child_node(doc, 0).is_some_and(|n| {
                    tree.is_kind(n, SK::XML_PI)
                        && tree
                            .first_token(n)
                            .is_some_and(|t| tree.is_tok_kind(t, TK::DIRECTIVE))
                });
                tree.child_node(doc, usize::from(has_decl))
                    .ok_or(EE::InvalidTarget)
            })?;
            let (owner, tok) = tree
                .first_token_with_owner(target_nid)
                .ok_or(EE::InvalidTarget)?;
            if parent_is_mixed(tree, target_nid) {
                mutate_mixed_comment(tree, owner, tok, true, body)?;
            } else {
                let (nl, ind) = (
                    detect_newline_with_ancestors(tree, owner),
                    leading_indent_bytes(tree, target_nid),
                );
                CommentEditor::mutate_head(
                    tree,
                    owner,
                    tok,
                    CommentStyle::XML_BLOCK,
                    &ind,
                    nl,
                    true,
                    body,
                )?;
            }
        }
        FS::InlineComment => {
            let nid = resolve_element_node(tree, cid)?;
            let (owner, tok) = tree.last_token_with_owner(nid).ok_or(EE::InvalidTarget)?;
            if parent_is_mixed(tree, nid) {
                mutate_mixed_comment(tree, owner, tok, false, body)?;
            } else {
                CommentEditor::mutate_inline(tree, owner, tok, CommentStyle::XML_BLOCK, body)?;
            }
        }
        FS::FooterComment => {
            let nid = cid.as_node().ok_or(EE::InvalidTarget)?;
            let nl = detect_newline_with_ancestors(tree, nid);
            match tree.kind_of(nid).ok_or(EE::InvalidTarget)? {
                SK::XML_DOCUMENT => {
                    let eof = tree.last_child_token(nid).ok_or(EE::InvalidTarget)?;
                    BatchEditor::run(tree, |ed| {
                        let mut lead = Vec::new();
                        if let Some(text) = body {
                            lead.push(make_xml_comment_piece(ed, text)?);
                            lead.push(ed.nl(nl)?);
                        }
                        ed.set_lead(nid, eof, lead);
                        Ok(())
                    })?;
                }
                SK::XML_ELEMENT => {
                    let (own_ind, c_ind, preserve) = (
                        leading_indent_bytes(tree, nid),
                        detect_child_indent(tree, nid),
                        XmlElement::has_xml_space_preserve(tree, nid),
                    );
                    if XmlElement::is_self_closing(tree, nid) {
                        if body.is_none() {
                            return Ok(());
                        }
                        expand_if_self_closing(tree, nid, !preserve)?;
                    }
                    let close_tag = element_close_tag(tree, nid).ok_or(EE::InvalidTarget)?;
                    let clt = tree.first_token(close_tag).ok_or(EE::InvalidTarget)?;
                    if has_text_or_cdata(tree, nid) || preserve {
                        mutate_mixed_comment(tree, close_tag, clt, true, body)?;
                    } else {
                        let ml = is_multiline_interior(tree, nid) || body.is_some();
                        if body.is_some() {
                            BatchEditor::run(tree, |ed| {
                                ensure_open_tag_newline(ed, nid, true, nl)
                            })?;
                        }
                        CommentEditor::mutate_footer(
                            tree,
                            close_tag,
                            clt,
                            CommentStyle::XML_BLOCK,
                            ml,
                            nl,
                            &c_ind,
                            &own_ind,
                            body,
                        )?;
                    }
                }
                _ => return Err(EE::InvalidTarget),
            }
        }
        _ => return Err(EE::UnspellableValue),
    }
    Ok(())
}
