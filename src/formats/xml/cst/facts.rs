//! XML attribute, namespace, processing instruction, and 4-zone comment fact mutations.

#![forbid(unsafe_code)]

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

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
    element_close_tag, element_depth, element_tag_name, is_valid_qname, is_xml_char,
    resolve_element_node, split_pi_token, validate_xml_pi,
};
use crate::model::cst::driver::{FactSelector, ValueSpec};
use crate::model::cst::editor::BatchEditor;
use crate::model::cst::helpers::{detect_newline_with_ancestors, push_indent_trivia};
use crate::model::cst::layout::EditError;
use crate::model::cst::tree::{
    ChildId, CstTree, NodeId, TokenId, TriviaKind, TriviaPiece, node_flags,
};
use crate::model::cst::trivia::{
    CommentEditor, CommentStyle, is_multiline_interior, leading_indent_bytes,
};
use crate::model::cst::{SyntaxKind, TokenKind};
use crate::model::facts::NamespaceTable;

fn parent_xml_space_preserve(tree: &CstTree, elem: NodeId) -> bool {
    let p = tree.parent_of(elem);
    !p.is_none() && XmlElement::has_xml_space_preserve(tree, p)
}

fn xmlns_attr_name(prefix: &str) -> String {
    if prefix.is_empty() {
        String::from("xmlns")
    } else {
        format!("xmlns:{prefix}")
    }
}

fn xml_space_for_val(tree: &CstTree, elem: NodeId, val: &[u8]) -> bool {
    match val {
        b"preserve" => true,
        b"default" => false,
        _ => parent_xml_space_preserve(tree, elem),
    }
}

fn attr_owner_and_name(tree: &CstTree, attr_nid: NodeId) -> Result<(NodeId, String), EditError> {
    let tag_nid = tree.parent_of(attr_nid);
    let elem = tree.parent_of(tag_nid);
    if tag_nid.is_none() || elem.is_none() {
        return Err(EditError::InvalidTarget);
    }
    let name =
        core::str::from_utf8(attr_name_bytes(tree, attr_nid).ok_or(EditError::InvalidTarget)?)
            .map_err(|_| EditError::InvalidTarget)?;
    Ok((elem, String::from(name)))
}

fn find_pi_child(
    tree: &CstTree,
    container: NodeId,
    pi_target: &str,
) -> Option<(usize, NodeId, TokenId)> {
    for (idx, &c) in tree.children_of(container).iter().enumerate() {
        if let Some(pi_nid) = c.as_node()
            && tree.is_kind(pi_nid, SyntaxKind::XML_PI)
            && let Some(tid) = tree.first_token(pi_nid)
            && tree.is_tok_kind(tid, TokenKind::PI)
            && split_pi_token(tree.token_bytes(tid)).is_some_and(|(t, _)| t == pi_target.as_bytes())
        {
            return Some((idx, pi_nid, tid));
        }
    }
    None
}

fn parent_is_mixed(tree: &CstTree, nid: NodeId) -> bool {
    let p = tree.parent_of(nid);
    !p.is_none() && tree.is_kind(p, SyntaxKind::XML_ELEMENT) && has_text_or_cdata(tree, p)
}

fn mutate_mixed_comment(
    tree: &mut CstTree,
    owner: NodeId,
    tok: TokenId,
    is_lead: bool,
    body: Option<&str>,
) -> Result<(), EditError> {
    let old = if is_lead {
        tree.leading_trivia(tok)
    } else {
        tree.trailing_trivia(tok)
    }
    .to_vec();
    let mut ed = BatchEditor::new(tree);
    let mut v: Vec<TriviaPiece> = old.into_iter().filter(|p| !p.kind().is_comment()).collect();
    if let Some(text) = body {
        let piece = make_xml_comment_piece(&mut ed, text)?;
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
    ed.commit()?;
    Ok(())
}

/// Propagates [`node_flags::XML_SPACE_PRESERVE`] from `root` to descendants, stopping at overrides.
pub(crate) fn propagate_xml_space_preserve(ed: &mut BatchEditor<'_>, root: NodeId, preserve: bool) {
    let mut stack = vec![root];
    while let Some(elem) = stack.pop() {
        let Some(node) = ed.tree().node(elem) else {
            continue;
        };
        if node.syntax_kind() != SyntaxKind::XML_ELEMENT
            || (elem != root && XmlElement::explicit_xml_space(ed.tree(), elem).is_some())
        {
            continue;
        }
        let fl = if preserve {
            node.flags | node_flags::XML_SPACE_PRESERVE
        } else {
            node.flags & !node_flags::XML_SPACE_PRESERVE
        };
        if fl != node.flags {
            ed.set_node_kind_flags(elem, SyntaxKind::XML_ELEMENT, fl);
        }
        for (_, child) in XmlElement::child_elements(ed.tree(), elem) {
            stack.push(child);
        }
    }
}

pub(crate) fn set_attr_node_value(
    tree: &mut CstTree,
    attr_nid: NodeId,
    value: &ValueSpec,
) -> Result<(), EditError> {
    let val_str = match value {
        ValueSpec::String(s) => s.clone(),
        ValueSpec::Int(n) => format!("{n}"),
        ValueSpec::Bool(b) => String::from(if *b { "true" } else { "false" }),
        ValueSpec::Float(f) if f.is_finite() => format!("{f}"),
        _ => return Err(EditError::UnspellableValue),
    };
    let (elem, name) = attr_owner_and_name(tree, attr_nid)?;
    if let Some(decl_pfx) = NamespaceTable::xmlns_prefix(name.as_bytes()) {
        let pfx = String::from(core::str::from_utf8(decl_pfx).map_err(|_| EditError::BadName)?);
        mutate_xml_ns_fact(tree, ChildId::node(elem)?, &pfx, Some(&val_str))
    } else {
        set_xml_attr_fact(tree, ChildId::node(elem)?, &name, &val_str)
    }
}

pub(crate) fn delete_attr_node(tree: &mut CstTree, attr_nid: NodeId) -> Result<(), EditError> {
    let (elem, name) = attr_owner_and_name(tree, attr_nid)?;
    if let Some(decl_pfx) = NamespaceTable::xmlns_prefix(name.as_bytes()) {
        let pfx = String::from(core::str::from_utf8(decl_pfx).map_err(|_| EditError::BadName)?);
        mutate_xml_ns_fact(tree, ChildId::node(elem)?, &pfx, None)
    } else {
        delete_xml_attr_fact(tree, ChildId::node(elem)?, &name)
    }
}

pub(crate) fn rename_attr_node(
    tree: &mut CstTree,
    attr_nid: NodeId,
    new_name: &str,
) -> Result<(), EditError> {
    if NamespaceTable::xmlns_prefix(new_name.as_bytes()).is_some() || new_name.starts_with("xmlns:")
    {
        return Err(EditError::BadName);
    }
    let (elem, old_name) = attr_owner_and_name(tree, attr_nid)?;
    if NamespaceTable::xmlns_prefix(old_name.as_bytes()).is_some() {
        return Err(EditError::InvalidTarget);
    }
    let anc_scope = effective_scope_at(tree, elem, false)?;
    let elem_tag = element_tag_name(tree, elem).ok_or(EditError::InvalidTarget)?;
    let (mut attrs, mut attr_val) = (Vec::new(), Vec::new());
    for a in element_attrs(tree, elem) {
        let av = decode_xml_attr(attr_raw_value_bytes(tree, a).ok_or(EditError::InvalidTarget)?)?
            .into_owned();
        let an = if a == attr_nid {
            attr_val.clone_from(&av);
            new_name.as_bytes().to_vec()
        } else {
            attr_name_bytes(tree, a)
                .ok_or(EditError::InvalidTarget)?
                .to_vec()
        };
        attrs.push((an, av));
    }
    validate_tag_with_attrs(&anc_scope, elem_tag, &attrs).map_err(|_| EditError::BadName)?;

    let name_tok = tree.first_token(attr_nid).ok_or(EditError::InvalidTarget)?;
    let new_preserve = if new_name == "xml:space" {
        Some(xml_space_for_val(tree, elem, &attr_val))
    } else if old_name == "xml:space" {
        Some(parent_xml_space_preserve(tree, elem))
    } else {
        None
    };

    let mut ed = BatchEditor::new(tree);
    ed.replace_token_bytes_in(attr_nid, name_tok, new_name.as_bytes().to_vec());
    if let Some(preserve) = new_preserve {
        propagate_xml_space_preserve(&mut ed, elem, preserve);
    }
    ed.commit()?;
    Ok(())
}

pub(crate) fn set_xml_attr_fact(
    tree: &mut CstTree,
    target: ChildId,
    name: &str,
    value: &str,
) -> Result<(), EditError> {
    if !is_valid_qname(name)
        || NamespaceTable::xmlns_prefix(name.as_bytes()).is_some()
        || name.starts_with("xmlns:")
    {
        return Err(EditError::BadName);
    }
    if !value.chars().all(is_xml_char) {
        return Err(EditError::UnspellableValue);
    }
    let elem = resolve_element_node(tree, target)?;
    let tag_nid = XmlElement::tag_node(tree, elem).ok_or(EditError::InvalidTarget)?;
    let anc_scope = effective_scope_at(tree, elem, false)?;
    let elem_tag = element_tag_name(tree, elem).ok_or(EditError::InvalidTarget)?;

    let mut attrs = extract_element_attrs(tree, elem)?;
    if let Some(slot) = attrs
        .iter_mut()
        .find(|(n, _)| n.as_slice() == name.as_bytes())
    {
        slot.1 = value.as_bytes().to_vec();
    } else {
        attrs.push((name.as_bytes().to_vec(), value.as_bytes().to_vec()));
    }
    validate_tag_with_attrs(&anc_scope, elem_tag, &attrs).map_err(|_| EditError::BadName)?;

    let new_preserve =
        (name == "xml:space").then(|| xml_space_for_val(tree, elem, value.as_bytes()));
    let mut ed = BatchEditor::new(tree);
    set_or_insert_attr_on_tag(&mut ed, tag_nid, name.as_bytes(), value)?;
    if let Some(preserve) = new_preserve {
        propagate_xml_space_preserve(&mut ed, elem, preserve);
    }
    ed.commit()?;
    Ok(())
}

pub(crate) fn delete_xml_attr_fact(
    tree: &mut CstTree,
    target: ChildId,
    name: &str,
) -> Result<(), EditError> {
    if NamespaceTable::xmlns_prefix(name.as_bytes()).is_some() {
        return Err(EditError::BadName);
    }
    let elem = resolve_element_node(tree, target)?;
    let tag_nid = XmlElement::tag_node(tree, elem).ok_or(EditError::InvalidTarget)?;
    let (idx, _) =
        XmlAttrList::find_attr(tree, tag_nid, name.as_bytes()).ok_or(EditError::NotFound)?;
    let new_preserve = (name == "xml:space").then(|| parent_xml_space_preserve(tree, elem));
    let mut ed = BatchEditor::new(tree);
    XmlAttrList::delete_attr(&mut ed, tag_nid, idx)?;
    if let Some(preserve) = new_preserve {
        propagate_xml_space_preserve(&mut ed, elem, preserve);
    }
    ed.commit()?;
    Ok(())
}

pub(crate) fn mutate_xml_ns_fact(
    tree: &mut CstTree,
    target: ChildId,
    prefix: &str,
    uri: Option<&str>,
) -> Result<(), EditError> {
    if let Some(u) = uri {
        validate_ns_decl_bytes(prefix.as_bytes(), u.as_bytes()).map_err(|e| match e {
            EditError::UnspellableValue => EditError::UnspellableValue,
            _ => EditError::BadName,
        })?;
    }
    let elem = resolve_element_node(tree, target)?;
    let tag_nid = XmlElement::tag_node(tree, elem).ok_or(EditError::InvalidTarget)?;
    let attr_name = xmlns_attr_name(prefix);
    let del_idx = if uri.is_none() {
        Some(
            XmlAttrList::find_attr(tree, tag_nid, attr_name.as_bytes())
                .ok_or(EditError::NotFound)?
                .0,
        )
    } else {
        None
    };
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
            EditError::BadName
        } else {
            EditError::InvalidTarget
        }
    })?;
    let mut ed = BatchEditor::new(tree);
    if let Some(u) = uri {
        set_or_insert_attr_on_tag(&mut ed, tag_nid, attr_name.as_bytes(), u)?;
    } else if let Some(idx) = del_idx {
        XmlAttrList::delete_attr(&mut ed, tag_nid, idx)?;
    }
    ed.commit()?;
    Ok(())
}

fn resolve_doc_or_element(
    tree: &CstTree,
    target: ChildId,
) -> Result<(NodeId, SyntaxKind), EditError> {
    if let Some(nid) = target
        .as_node()
        .filter(|&n| tree.is_kind(n, SyntaxKind::XML_DOCUMENT))
    {
        return Ok((nid, SyntaxKind::XML_DOCUMENT));
    }
    Ok((resolve_element_node(tree, target)?, SyntaxKind::XML_ELEMENT))
}

pub(crate) fn set_xml_pi_fact(
    tree: &mut CstTree,
    target: ChildId,
    pi_target: &str,
    data: &str,
) -> Result<(), EditError> {
    validate_xml_pi(pi_target, data)?;
    let (container, kind) = resolve_doc_or_element(tree, target)?;
    if let Some((_, pi_nid, tid)) = find_pi_child(tree, container, pi_target) {
        let raw = if data.is_empty() {
            format!("<?{pi_target}?>")
        } else {
            format!("<?{pi_target} {data}?>")
        };
        let mut ed = BatchEditor::new(tree);
        ed.replace_token_bytes_in(pi_nid, tid, raw.into_bytes());
        ed.commit()?;
        return Ok(());
    }

    let nl = detect_newline_with_ancestors(tree, container);
    if kind == SyntaxKind::XML_DOCUMENT {
        let insert_idx = tree
            .children_of(container)
            .iter()
            .position(|c| {
                c.as_node()
                    .is_some_and(|n| tree.is_kind(n, SyntaxKind::XML_ELEMENT))
            })
            .unwrap_or(0);
        let bom_transfer = (insert_idx == 0)
            .then(|| {
                let (owner, tok) = tree
                    .children_of(container)
                    .first()?
                    .as_node()
                    .and_then(|n| tree.first_token_with_owner(n))?;
                let lead = tree.leading_trivia(tok);
                let bom = lead
                    .first()
                    .copied()
                    .filter(|p| p.kind() == TriviaKind::Other)?;
                Some((owner, tok, bom, lead[1..].to_vec()))
            })
            .flatten();
        let mut ed = BatchEditor::new(tree);
        let mut lead = Vec::new();
        if let Some((owner, tok, bom, rest)) = bom_transfer {
            ed.set_lead(owner, tok, rest);
            lead.push(bom);
        }
        let trail = vec![ed.nl(nl)?];
        let pi = build_xml_pi(&mut ed, pi_target, data, &lead, &trail)?;
        ed.insert_child(container, insert_idx, ChildId::node(pi)?);
        ed.commit()?;
        return Ok(());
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
    let (mut ed, mut lead, mut trail) = (BatchEditor::new(tree), Vec::new(), Vec::new());
    ensure_open_tag_newline(&mut ed, container, ml, nl)?;
    if ml {
        push_indent_trivia(&mut ed, &c_ind, &mut lead)?;
        trail.push(ed.nl(nl)?);
    }
    let pi = build_xml_pi(&mut ed, pi_target, data, &lead, &trail)?;
    ed.insert_child(container, 1, ChildId::node(pi)?);
    ed.commit()?;
    Ok(())
}

pub(crate) fn delete_xml_pi_fact(
    tree: &mut CstTree,
    target: ChildId,
    pi_target: &str,
) -> Result<(), EditError> {
    let (container, kind) = resolve_doc_or_element(tree, target)?;
    let (pos, _, _) = find_pi_child(tree, container, pi_target).ok_or(EditError::NotFound)?;
    let bom_transfer = (kind == SyntaxKind::XML_DOCUMENT && pos == 0)
        .then(|| {
            let kids = tree.children_of(container);
            let bom = kids[0]
                .as_node()
                .and_then(|n| tree.first_token(n))
                .and_then(|t| tree.leading_trivia(t).first().copied())
                .filter(|p| p.kind() == TriviaKind::Other)?;
            let next = kids
                .get(1)?
                .as_node()
                .and_then(|n| tree.first_token_with_owner(n))?;
            Some((bom, next))
        })
        .flatten();
    let mut ed = BatchEditor::new(tree);
    if let Some((bom, (next_owner, next_tok))) = bom_transfer {
        let mut combined = vec![bom];
        combined.extend_from_slice(ed.tree().leading_trivia(next_tok));
        ed.set_lead(next_owner, next_tok, combined);
    }
    ed.remove_child(container, pos);
    ed.commit()?;
    Ok(())
}

pub(crate) fn make_xml_comment_piece(
    ed: &mut BatchEditor<'_>,
    body: &str,
) -> Result<TriviaPiece, EditError> {
    CommentEditor::make_piece(ed, CommentStyle::XML_BLOCK, body, true)
}

pub(crate) fn mutate_xml_comment(
    tree: &mut CstTree,
    cid: ChildId,
    sel: FactSelector,
    body: Option<&str>,
) -> Result<(), EditError> {
    match sel {
        FactSelector::HeadComment => {
            let target_nid = resolve_element_node(tree, cid).or_else(|_| {
                let doc = cid
                    .as_node()
                    .filter(|&n| tree.is_kind(n, SyntaxKind::XML_DOCUMENT))
                    .ok_or(EditError::InvalidTarget)?;
                let kids = tree.children_of(doc);
                let has_decl = kids.first().and_then(|c| c.as_node()).is_some_and(|n| {
                    tree.is_kind(n, SyntaxKind::XML_PI)
                        && tree
                            .first_token(n)
                            .is_some_and(|t| tree.is_tok_kind(t, TokenKind::DIRECTIVE))
                });
                kids.get(usize::from(has_decl))
                    .and_then(|c| c.as_node())
                    .ok_or(EditError::InvalidTarget)
            })?;
            let (owner, tok) = tree
                .first_token_with_owner(target_nid)
                .ok_or(EditError::InvalidTarget)?;
            if parent_is_mixed(tree, target_nid) {
                mutate_mixed_comment(tree, owner, tok, true, body)?;
            } else {
                let nl = detect_newline_with_ancestors(tree, owner);
                let ind = leading_indent_bytes(tree, target_nid);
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
        FactSelector::InlineComment => {
            let nid = resolve_element_node(tree, cid)?;
            let (owner, tok) = tree
                .last_token_with_owner(nid)
                .ok_or(EditError::InvalidTarget)?;
            if parent_is_mixed(tree, nid) {
                mutate_mixed_comment(tree, owner, tok, false, body)?;
            } else {
                CommentEditor::mutate_inline(tree, owner, tok, CommentStyle::XML_BLOCK, body)?;
            }
        }
        FactSelector::FooterComment => {
            let nid = cid.as_node().ok_or(EditError::InvalidTarget)?;
            let nl = detect_newline_with_ancestors(tree, nid);
            match tree.kind_of(nid).ok_or(EditError::InvalidTarget)? {
                SyntaxKind::XML_DOCUMENT => {
                    let eof = tree.last_child_token(nid).ok_or(EditError::InvalidTarget)?;
                    let (mut ed, mut lead) = (BatchEditor::new(tree), Vec::new());
                    if let Some(text) = body {
                        lead.push(make_xml_comment_piece(&mut ed, text)?);
                        lead.push(ed.nl(nl)?);
                    }
                    ed.set_lead(nid, eof, lead);
                    ed.commit()?;
                }
                SyntaxKind::XML_ELEMENT => {
                    let (own_ind, c_ind) = (
                        leading_indent_bytes(tree, nid),
                        detect_child_indent(tree, nid),
                    );
                    if XmlElement::is_self_closing(tree, nid) {
                        if body.is_none() {
                            return Ok(());
                        }
                        expand_if_self_closing(tree, nid, true)?;
                    }
                    let close_tag = element_close_tag(tree, nid).ok_or(EditError::InvalidTarget)?;
                    let clt = tree
                        .first_token(close_tag)
                        .ok_or(EditError::InvalidTarget)?;
                    if has_text_or_cdata(tree, nid) {
                        mutate_mixed_comment(tree, close_tag, clt, true, body)?;
                    } else {
                        let ml = is_multiline_interior(tree, nid) || body.is_some();
                        if body.is_some() {
                            let mut ed = BatchEditor::new(tree);
                            ensure_open_tag_newline(&mut ed, nid, true, nl)?;
                            ed.commit()?;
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
                _ => return Err(EditError::InvalidTarget),
            }
        }
        _ => return Err(EditError::UnspellableValue),
    }
    Ok(())
}
