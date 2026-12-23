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
use crate::model::cst::layout::{EditError, XmlAttrList, XmlElement};
use crate::model::cst::tree::{ChildId, CstTree, NodeId, TriviaKind, TriviaPiece, node_flags};
use crate::model::cst::trivia::{
    classify_item_leading, is_multiline_interior, leading_indent_bytes,
};
use crate::model::cst::{SyntaxKind, TokenKind};
use crate::model::facts::NamespaceTable;

fn parent_xml_space_preserve(tree: &CstTree, elem: NodeId) -> bool {
    tree.node(elem)
        .map(|n| NodeId(n.parent))
        .filter(|p| !p.is_none())
        .is_some_and(|p| XmlElement::has_xml_space_preserve(tree, p))
}

/// Propagates [`node_flags::XML_SPACE_PRESERVE`] from `root` to all descendants, stopping at
/// nested elements that carry their own explicit `xml:space` attribute override.
pub(crate) fn propagate_xml_space_preserve(ed: &mut BatchEditor<'_>, root: NodeId, preserve: bool) {
    let mut stack = vec![root];
    while let Some(elem) = stack.pop() {
        let Some(node) = ed.tree().node(elem) else {
            continue;
        };
        if node.syntax_kind() != SyntaxKind::XML_ELEMENT {
            continue;
        }
        if elem != root && XmlElement::explicit_xml_space(ed.tree(), elem).is_some() {
            continue;
        }
        let mut fl = node.flags;
        if preserve {
            fl |= node_flags::XML_SPACE_PRESERVE;
        } else {
            fl &= !node_flags::XML_SPACE_PRESERVE;
        }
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
    let tag_nid = NodeId(tree.node(attr_nid).ok_or(EditError::InvalidTarget)?.parent);
    let elem = NodeId(tree.node(tag_nid).ok_or(EditError::InvalidTarget)?.parent);
    let name =
        core::str::from_utf8(attr_name_bytes(tree, attr_nid).ok_or(EditError::InvalidTarget)?)
            .map_err(|_| EditError::InvalidTarget)?;
    let name_owned = String::from(name);
    if let Some(decl_pfx) = NamespaceTable::xmlns_prefix(name_owned.as_bytes()) {
        let pfx = String::from(core::str::from_utf8(decl_pfx).map_err(|_| EditError::BadName)?);
        set_xml_ns_fact(tree, ChildId::node(elem)?, &pfx, &val_str)
    } else {
        set_xml_attr_fact(tree, ChildId::node(elem)?, &name_owned, &val_str)
    }
}

pub(crate) fn delete_attr_node(tree: &mut CstTree, attr_nid: NodeId) -> Result<(), EditError> {
    let tag_nid = NodeId(tree.node(attr_nid).ok_or(EditError::InvalidTarget)?.parent);
    let elem = NodeId(tree.node(tag_nid).ok_or(EditError::InvalidTarget)?.parent);
    let name = String::from(
        core::str::from_utf8(attr_name_bytes(tree, attr_nid).ok_or(EditError::InvalidTarget)?)
            .map_err(|_| EditError::InvalidTarget)?,
    );
    if let Some(decl_pfx) = NamespaceTable::xmlns_prefix(name.as_bytes()) {
        let pfx = String::from(core::str::from_utf8(decl_pfx).map_err(|_| EditError::BadName)?);
        delete_xml_ns_fact(tree, ChildId::node(elem)?, &pfx)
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
    let tag_nid = NodeId(tree.node(attr_nid).ok_or(EditError::InvalidTarget)?.parent);
    let elem = NodeId(tree.node(tag_nid).ok_or(EditError::InvalidTarget)?.parent);
    let old_name = attr_name_bytes(tree, attr_nid)
        .ok_or(EditError::InvalidTarget)?
        .to_vec();
    if NamespaceTable::xmlns_prefix(&old_name).is_some() {
        return Err(EditError::InvalidTarget);
    }
    let anc_scope = effective_scope_at(tree, elem, false)?;
    let elem_tag = element_tag_name(tree, elem).ok_or(EditError::InvalidTarget)?;
    let mut attrs = Vec::new();
    let mut attr_val_decoded = Vec::new();
    for a in element_attrs(tree, elem) {
        let av = decode_xml_attr(attr_raw_value_bytes(tree, a).ok_or(EditError::InvalidTarget)?)?;
        let an = if a == attr_nid {
            attr_val_decoded.clone_from(&av);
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
        Some(match attr_val_decoded.as_slice() {
            b"preserve" => true,
            b"default" => false,
            _ => parent_xml_space_preserve(tree, elem),
        })
    } else if old_name == b"xml:space" {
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

    let new_preserve = (name == "xml:space").then(|| match value {
        "preserve" => true,
        "default" => false,
        _ => parent_xml_space_preserve(tree, elem),
    });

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

pub(crate) fn set_xml_ns_fact(
    tree: &mut CstTree,
    target: ChildId,
    prefix: &str,
    uri: &str,
) -> Result<(), EditError> {
    validate_ns_decl_bytes(prefix.as_bytes(), uri.as_bytes()).map_err(|e| match e {
        EditError::UnspellableValue => EditError::UnspellableValue,
        _ => EditError::BadName,
    })?;
    let elem = resolve_element_node(tree, target)?;
    let tag_nid = XmlElement::tag_node(tree, elem).ok_or(EditError::InvalidTarget)?;
    let attr_name = if prefix.is_empty() {
        String::from("xmlns")
    } else {
        format!("xmlns:{prefix}")
    };
    let anc_scope = effective_scope_at(tree, elem, false)?;
    validate_subtree_namespaces_override(
        tree,
        elem,
        &anc_scope,
        element_depth(tree, elem),
        Some((attr_name.as_bytes(), Some(uri.as_bytes()))),
    )
    .map_err(|_| EditError::BadName)?;

    let mut ed = BatchEditor::new(tree);
    set_or_insert_attr_on_tag(&mut ed, tag_nid, attr_name.as_bytes(), uri)?;
    ed.commit()?;
    Ok(())
}

pub(crate) fn delete_xml_ns_fact(
    tree: &mut CstTree,
    target: ChildId,
    prefix: &str,
) -> Result<(), EditError> {
    let elem = resolve_element_node(tree, target)?;
    let tag_nid = XmlElement::tag_node(tree, elem).ok_or(EditError::InvalidTarget)?;
    let attr_name = if prefix.is_empty() {
        String::from("xmlns")
    } else {
        format!("xmlns:{prefix}")
    };
    let (idx, _) =
        XmlAttrList::find_attr(tree, tag_nid, attr_name.as_bytes()).ok_or(EditError::NotFound)?;
    let anc_scope = effective_scope_at(tree, elem, false)?;
    validate_subtree_namespaces_override(
        tree,
        elem,
        &anc_scope,
        element_depth(tree, elem),
        Some((attr_name.as_bytes(), None)),
    )
    .map_err(|_| EditError::InvalidTarget)?;

    let mut ed = BatchEditor::new(tree);
    XmlAttrList::delete_attr(&mut ed, tag_nid, idx)?;
    ed.commit()?;
    Ok(())
}

fn resolve_doc_or_element(
    tree: &CstTree,
    target: ChildId,
) -> Result<(NodeId, SyntaxKind), EditError> {
    if let Some(nid) = target.as_node()
        && tree
            .node(nid)
            .is_some_and(|n| n.syntax_kind() == SyntaxKind::XML_DOCUMENT)
    {
        return Ok((nid, SyntaxKind::XML_DOCUMENT));
    }
    let elem = resolve_element_node(tree, target)?;
    Ok((elem, SyntaxKind::XML_ELEMENT))
}

pub(crate) fn set_xml_pi_fact(
    tree: &mut CstTree,
    target: ChildId,
    pi_target: &str,
    data: &str,
) -> Result<(), EditError> {
    validate_xml_pi(pi_target, data)?;
    let (container, kind) = resolve_doc_or_element(tree, target)?;

    // Update existing matching `XML_PI` in place if present.
    for &c in tree.children_of(container) {
        if let Some(pi_nid) = c.as_node()
            && tree
                .node(pi_nid)
                .is_some_and(|n| n.syntax_kind() == SyntaxKind::XML_PI)
            && let Some(tid) = tree.first_token(pi_nid)
            && tree
                .token(tid)
                .is_some_and(|t| t.token_kind() == TokenKind::PI)
            && split_pi_token(tree.token_bytes(tid)).is_some_and(|(t, _)| t == pi_target.as_bytes())
        {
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
    }

    let nl = detect_newline_with_ancestors(tree, container);
    if kind == SyntaxKind::XML_DOCUMENT {
        // Insert after XML declaration (if any) and before root element.
        let insert_idx = tree
            .children_of(container)
            .iter()
            .position(|c| {
                c.as_node()
                    .and_then(|n| tree.node(n))
                    .is_some_and(|n| n.syntax_kind() == SyntaxKind::XML_ELEMENT)
            })
            .unwrap_or(0);
        // If inserting at slot 0, relocate any leading raw UTF-8 BOM onto the inserted PI.
        let bom_transfer = if insert_idx == 0 {
            tree.children_of(container)
                .first()
                .and_then(|c| c.as_node())
                .and_then(|n| tree.first_token_with_owner(n))
                .and_then(|(owner, tok)| {
                    let lead = tree.leading_trivia(tok);
                    let bom = lead
                        .first()
                        .copied()
                        .filter(|p| p.kind() == TriviaKind::Other)?;
                    Some((owner, tok, bom, lead[1..].to_vec()))
                })
        } else {
            None
        };
        let mut ed = BatchEditor::new(tree);
        let mut pi_lead = Vec::new();
        if let Some((owner, tok, bom, rest)) = bom_transfer {
            ed.replace_trivia_in(owner, tok, Some(rest), None);
            pi_lead.push(bom);
        }
        let trail = vec![ed.make_synth_trivia(TriviaKind::Newline, nl)?];
        let pi = build_xml_pi(&mut ed, pi_target, data, &pi_lead, &trail)?;
        ed.splice_children(container, insert_idx..insert_idx, vec![ChildId::node(pi)?]);
        ed.commit()?;
        return Ok(());
    }

    let was_empty = XmlElement::is_self_closing(tree, container);
    let preserve = XmlElement::has_xml_space_preserve(tree, container);
    let ml = !preserve
        && !has_text_or_cdata(tree, container)
        && (is_multiline_interior(tree, container) || was_empty);
    let c_ind = if ml {
        detect_child_indent(tree, container)
    } else {
        Vec::new()
    };
    expand_if_self_closing(tree, container, ml)?;
    let mut ed = BatchEditor::new(tree);
    ensure_open_tag_newline(&mut ed, container, ml, nl)?;
    let mut lead = Vec::new();
    let mut trail = Vec::new();
    if ml {
        push_indent_trivia(&mut ed, &c_ind, &mut lead)?;
        trail.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
    }
    let pi = build_xml_pi(&mut ed, pi_target, data, &lead, &trail)?;
    ed.splice_children(container, 1..1, vec![ChildId::node(pi)?]);
    ed.commit()?;
    Ok(())
}

pub(crate) fn delete_xml_pi_fact(
    tree: &mut CstTree,
    target: ChildId,
    pi_target: &str,
) -> Result<(), EditError> {
    let (container, kind) = resolve_doc_or_element(tree, target)?;
    let pos = tree
        .children_of(container)
        .iter()
        .position(|c| {
            c.as_node().is_some_and(|pi_nid| {
                tree.node(pi_nid)
                    .is_some_and(|n| n.syntax_kind() == SyntaxKind::XML_PI)
                    && tree.first_token(pi_nid).is_some_and(|tid| {
                        tree.token(tid)
                            .is_some_and(|t| t.token_kind() == TokenKind::PI)
                            && split_pi_token(tree.token_bytes(tid))
                                .is_some_and(|(t, _)| t == pi_target.as_bytes())
                    })
            })
        })
        .ok_or(EditError::NotFound)?;

    // Preserve a raw UTF-8 BOM when removing a slot-0 document-level PI.
    let bom_transfer = if kind == SyntaxKind::XML_DOCUMENT && pos == 0 {
        let bom = tree.children_of(container)[0]
            .as_node()
            .and_then(|n| tree.first_token(n))
            .and_then(|t| tree.leading_trivia(t).first().copied())
            .filter(|p| p.kind() == TriviaKind::Other);
        let next = tree
            .children_of(container)
            .get(1)
            .and_then(|c| c.as_node())
            .and_then(|n| tree.first_token_with_owner(n));
        bom.zip(next)
    } else {
        None
    };

    let mut ed = BatchEditor::new(tree);
    if let Some((bom, (next_owner, next_tok))) = bom_transfer {
        let mut combined = vec![bom];
        combined.extend_from_slice(ed.tree().leading_trivia(next_tok));
        ed.replace_trivia_in(next_owner, next_tok, Some(combined), None);
    }
    ed.splice_children(container, pos..pos + 1, Vec::new());
    ed.commit()?;
    Ok(())
}

pub(crate) fn make_xml_comment_piece(
    ed: &mut BatchEditor<'_>,
    body: &str,
) -> Result<TriviaPiece, EditError> {
    let formatted = if body.starts_with(' ') || body.ends_with(' ') {
        format!("<!--{body}-->")
    } else {
        format!("<!-- {body} -->")
    };
    Ok(ed.make_synth_trivia(TriviaKind::BlockComment, formatted.as_bytes())?)
}

pub(crate) fn mutate_xml_comment(
    tree: &mut CstTree,
    cid: ChildId,
    sel: FactSelector,
    body: Option<&str>,
) -> Result<(), EditError> {
    match sel {
        FactSelector::HeadComment => {
            let target_nid = if let Ok(elem) = resolve_element_node(tree, cid) {
                elem
            } else {
                let doc = cid.as_node().ok_or(EditError::InvalidTarget)?;
                if tree
                    .node(doc)
                    .is_none_or(|n| n.syntax_kind() != SyntaxKind::XML_DOCUMENT)
                {
                    return Err(EditError::InvalidTarget);
                }
                let kids = tree.children_of(doc);
                let starts_with_xml_decl =
                    kids.first().and_then(|c| c.as_node()).is_some_and(|n| {
                        tree.node(n)
                            .is_some_and(|nd| nd.syntax_kind() == SyntaxKind::XML_PI)
                            && tree
                                .first_token(n)
                                .and_then(|t| tree.token(t))
                                .is_some_and(|t| t.token_kind() == TokenKind::DIRECTIVE)
                    });
                let slot = usize::from(starts_with_xml_decl);
                kids.get(slot)
                    .and_then(|c| c.as_node())
                    .ok_or(EditError::InvalidTarget)?
            };
            let (owner, tok) = tree
                .first_token_with_owner(target_nid)
                .ok_or(EditError::InvalidTarget)?;
            let old_lead = tree.leading_trivia(tok).to_vec();
            let split = classify_item_leading(&old_lead);
            let nl = detect_newline_with_ancestors(tree, owner);
            let ind = leading_indent_bytes(tree, target_nid);
            let parent_mixed = tree
                .node(target_nid)
                .map(|n| NodeId(n.parent))
                .is_some_and(|p| {
                    tree.node(p)
                        .is_some_and(|pn| pn.syntax_kind() == SyntaxKind::XML_ELEMENT)
                        && has_text_or_cdata(tree, p)
                });
            let mut ed = BatchEditor::new(tree);
            let mut lead = Vec::new();
            if parent_mixed {
                for p in old_lead {
                    if !p.kind().is_comment() {
                        lead.push(p);
                    }
                }
                if let Some(text) = body {
                    lead.push(make_xml_comment_piece(&mut ed, text)?);
                }
            } else {
                if split.detached_end > 0 {
                    lead.extend_from_slice(&old_lead[..split.detached_end]);
                } else if let Some(b) = old_lead
                    .first()
                    .copied()
                    .filter(|p| p.kind() == TriviaKind::Other)
                {
                    lead.push(b);
                }
                if let Some(text) = body {
                    push_indent_trivia(&mut ed, &ind, &mut lead)?;
                    lead.push(make_xml_comment_piece(&mut ed, text)?);
                    lead.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
                }
                push_indent_trivia(&mut ed, &ind, &mut lead)?;
            }
            ed.replace_trivia_in(owner, tok, Some(lead), None);
            ed.commit()?;
        }
        FactSelector::InlineComment => {
            let nid = resolve_element_node(tree, cid)?;
            let (owner, tok) = tree
                .last_token_with_owner(nid)
                .ok_or(EditError::InvalidTarget)?;
            let old_tr = tree.trailing_trivia(tok).to_vec();
            let nl_pos = old_tr.iter().position(|p| p.kind() == TriviaKind::Newline);
            let parent_mixed = tree.node(nid).map(|n| NodeId(n.parent)).is_some_and(|p| {
                tree.node(p)
                    .is_some_and(|pn| pn.syntax_kind() == SyntaxKind::XML_ELEMENT)
                    && has_text_or_cdata(tree, p)
            });
            let mut ed = BatchEditor::new(tree);
            let tr = if parent_mixed {
                let mut v: Vec<TriviaPiece> = old_tr
                    .into_iter()
                    .filter(|p| !p.kind().is_comment())
                    .collect();
                if let Some(text) = body {
                    v.insert(0, make_xml_comment_piece(&mut ed, text)?);
                }
                v
            } else if let Some(text) = body {
                let mut v = vec![
                    ed.make_synth_trivia(TriviaKind::Space, b" ")?,
                    make_xml_comment_piece(&mut ed, text)?,
                ];
                if let Some(p) = nl_pos {
                    v.extend_from_slice(&old_tr[p..]);
                }
                v
            } else if let Some(p) = nl_pos {
                old_tr[p..].to_vec()
            } else {
                old_tr
                    .into_iter()
                    .filter(|p| !p.kind().is_comment())
                    .collect()
            };
            ed.replace_trivia_in(owner, tok, None, Some(tr));
            ed.commit()?;
        }
        FactSelector::FooterComment => {
            let nid = cid.as_node().ok_or(EditError::InvalidTarget)?;
            let kind = tree
                .node(nid)
                .ok_or(EditError::InvalidTarget)?
                .syntax_kind();
            if kind == SyntaxKind::XML_DOCUMENT {
                let eof = tree
                    .children_of(nid)
                    .last()
                    .and_then(|c| c.as_token())
                    .ok_or(EditError::InvalidTarget)?;
                let nl = detect_newline_with_ancestors(tree, nid);
                let mut ed = BatchEditor::new(tree);
                let mut lead = Vec::new();
                if let Some(text) = body {
                    lead.push(make_xml_comment_piece(&mut ed, text)?);
                    lead.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
                }
                ed.replace_trivia_in(nid, eof, Some(lead), None);
                ed.commit()?;
                return Ok(());
            }
            if kind != SyntaxKind::XML_ELEMENT {
                return Err(EditError::InvalidTarget);
            }
            let nl = detect_newline_with_ancestors(tree, nid);
            let own_ind = leading_indent_bytes(tree, nid);
            let c_ind = detect_child_indent(tree, nid);
            if XmlElement::is_self_closing(tree, nid) {
                if body.is_none() {
                    return Ok(());
                }
                expand_if_self_closing(tree, nid, true)?;
            }
            let has_text_child = has_text_or_cdata(tree, nid);
            let close_tag = element_close_tag(tree, nid).ok_or(EditError::InvalidTarget)?;
            let clt = tree
                .first_token(close_tag)
                .ok_or(EditError::InvalidTarget)?;
            let ml = is_multiline_interior(tree, nid) || body.is_some();
            let old_lead = tree.leading_trivia(clt).to_vec();
            let mut ed = BatchEditor::new(tree);
            let mut lead = Vec::new();
            if has_text_child {
                for p in old_lead {
                    if !p.kind().is_comment() {
                        lead.push(p);
                    }
                }
                if let Some(text) = body {
                    lead.push(make_xml_comment_piece(&mut ed, text)?);
                }
            } else if let Some(text) = body {
                ensure_open_tag_newline(&mut ed, nid, true, nl)?;
                push_indent_trivia(&mut ed, &c_ind, &mut lead)?;
                lead.push(make_xml_comment_piece(&mut ed, text)?);
                lead.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
                push_indent_trivia(&mut ed, &own_ind, &mut lead)?;
            } else if ml {
                push_indent_trivia(&mut ed, &own_ind, &mut lead)?;
            }
            ed.replace_trivia_in(close_tag, clt, Some(lead), None);
            ed.commit()?;
        }
        _ => return Err(EditError::UnspellableValue),
    }
    Ok(())
}
