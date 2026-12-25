//! XML 1.0 + Namespaces [`CstEditDriver`] implementation: path resolution, repeated-element
//! virtual array operations, and Δ-indent + namespace-fixup `move_node`.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use super::build::{
    XmlBuildCtx, build_xml_element, build_xml_member_elements, child_outer_trivia,
    clone_parsed_xml_element, ensure_open_tag_newline, ensure_prev_child_newline,
    expand_if_self_closing, format_xml_scalar_for_text, parse_raw_xml_body, parse_raw_xml_element,
    set_or_insert_attrs_on_tag, shift_xml_subtree_indent,
};
use super::facts::{
    delete_attr_node, delete_xml_attr_fact, delete_xml_pi_fact, mutate_xml_comment,
    mutate_xml_ns_fact, rename_attr_node, set_attr_node_value, set_xml_attr_fact, set_xml_pi_fact,
};
use super::format::{
    compact_element_flow, has_text_or_cdata, reflow_element_block, strip_element_interior_tag_ws,
};
use super::layout::{XmlAttrList, XmlElement};
use super::ns::{
    EffectiveNsScope, compute_ns_fixup_decls, effective_scope_at, expand_element_in_tree,
    expand_element_with_parent_scope, extract_element_attrs, snapshot_subtree_ns_needs,
    validate_subtree_namespaces, validate_tag_with_attrs,
};
use super::parse::parse_xml_cst;
use super::project::project_xml_tape;
use super::{
    MAX_XML_DEPTH, XmlCstAdapter, detect_child_indent, element_close_name_token, element_close_tag,
    element_depth, element_open_name_token, element_tag_name, is_valid_qname, is_xml_char,
    resolve_element_node, root_element, same_name_siblings, subtree_height, validate_xml_comment,
};
use crate::model::TreeTape;
use crate::model::cst::driver::{
    CstEditDriver, DeleteOutcome, EditStep, FactEdit, FactSelector, InsertSpec, Position, ValueSpec,
};
use crate::model::cst::editor::{BatchEditor, TapeProvenance};
use crate::model::cst::helpers::{
    apply_hoisted_comment, clone_subtree, clone_trivia_self, compute_hoisted_comment,
    detect_newline_with_ancestors, make_indent_step, node_outer_trivia, node_parent_and_slot,
    push_indent_trivia, resolve_position_in_slots, splice_reordered_slots, strip_trailing_hws_len,
    validate_permutation,
};
use crate::model::cst::layout::EditError;
use crate::model::cst::source::SourceBuf;
use crate::model::cst::tree::{ChildId, CstTree, IndexKeyKind, NodeId, TriviaKind};
use crate::model::cst::trivia::{
    CommentPolicy, classify_item_leading, is_multiline_interior, leading_indent_bytes,
};
use crate::model::cst::{CstLimitError, SyntaxKind, TokenKind};
use crate::model::facts::{NamespaceTable, TreeFacts};

impl CstEditDriver for XmlCstAdapter {
    fn parse(&self, src: SourceBuf) -> Result<CstTree, EditError> {
        parse_xml_cst(src)
    }

    fn validate_bytes(&self, bytes: &[u8]) -> Result<(), EditError> {
        core::str::from_utf8(bytes).map_err(|_| EditError::InvalidResult)?;
        Ok(())
    }

    fn project_tape<'t>(
        &self,
        tree: &'t CstTree,
    ) -> Result<(TreeTape<'t>, Option<TreeFacts>, Vec<TapeProvenance>), EditError> {
        project_xml_tape(tree)
    }

    fn root_value_node(&self, tree: &CstTree) -> Option<NodeId> {
        let root = tree.root();
        tree.is_kind(root, SyntaxKind::XML_DOCUMENT).then_some(root)
    }

    fn resolve_step(
        &self,
        tree: &mut CstTree,
        cur: NodeId,
        step: EditStep<'_>,
    ) -> Result<NodeId, EditError> {
        match (tree.kind_of(cur).ok_or(EditError::InvalidTarget)?, step) {
            (SyntaxKind::XML_DOCUMENT, EditStep::Key(k)) => {
                let re = root_element(tree).ok_or(EditError::NotFound)?;
                (element_tag_name(tree, re) == Some(k.as_bytes()))
                    .then_some(re)
                    .ok_or(EditError::NotFound)
            }
            (SyntaxKind::XML_DOCUMENT, EditStep::ExpandedName { uri, local }) => {
                let re = root_element(tree).ok_or(EditError::NotFound)?;
                let (e_uri, e_local) = expand_element_in_tree(tree, re)?;
                (e_local == local.as_bytes() && e_uri.as_deref().unwrap_or(b"") == uri.as_bytes())
                    .then_some(re)
                    .ok_or(EditError::NotFound)
            }
            (SyntaxKind::XML_ELEMENT, EditStep::Key(k)) => {
                let idx = tree
                    .find_child_indexed(cur, IndexKeyKind::ElementName, k.as_bytes(), |t, c| {
                        let nid = c.as_node()?;
                        t.is_kind(nid, SyntaxKind::XML_ELEMENT)
                            .then(|| element_tag_name(t, nid))
                            .flatten()
                    })
                    .ok_or(EditError::NotFound)?;
                tree.children_of(cur)[idx]
                    .as_node()
                    .ok_or(EditError::InvalidTarget)
            }
            (SyntaxKind::XML_ELEMENT, EditStep::ExpandedName { uri, local }) => {
                let parent_scope = effective_scope_at(tree, cur, true)?;
                let children: Vec<NodeId> = XmlElement::child_elements(tree, cur)
                    .map(|(_, n)| n)
                    .collect();
                for child in children {
                    let (e_uri, e_local) =
                        expand_element_with_parent_scope(tree, child, &parent_scope)?;
                    if e_local == local.as_bytes()
                        && e_uri.as_deref().unwrap_or(b"") == uri.as_bytes()
                    {
                        return Ok(child);
                    }
                }
                Err(EditError::NotFound)
            }
            (SyntaxKind::XML_ELEMENT, EditStep::Attr(name)) => {
                let tag = XmlElement::tag_node(tree, cur).ok_or(EditError::InvalidTarget)?;
                XmlAttrList::find_attr(tree, tag, name.as_bytes())
                    .map(|(_, a)| a)
                    .ok_or(EditError::NotFound)
            }
            (SyntaxKind::XML_ELEMENT, EditStep::Index(i)) => {
                let (_, sibs) = same_name_siblings(tree, cur).ok_or(EditError::NotFound)?;
                if sibs.len() < 2 || sibs[0].1 != cur {
                    return Err(EditError::NotFound);
                }
                sibs.get(i).map(|&(_, nid)| nid).ok_or(EditError::NotFound)
            }
            _ => Err(EditError::NotFound),
        }
    }

    fn set(&self, tree: &mut CstTree, target: ChildId, value: ValueSpec) -> Result<(), EditError> {
        if let Some(attr_nid) = target
            .as_node()
            .filter(|&n| tree.is_kind(n, SyntaxKind::XML_ATTR))
        {
            return set_attr_node_value(tree, attr_nid, &value);
        }
        if let ValueSpec::Raw(raw) = value {
            return self.replace_raw(tree, target, &raw);
        }
        let elem = resolve_element_node(tree, target)?;
        if let ValueSpec::Array(items) = value {
            return set_element_array(tree, elem, &items);
        }
        if value.is_scalar() {
            let preserve = XmlElement::has_xml_space_preserve(tree, elem);
            let escaped = format_xml_scalar_for_text(&value, preserve)?;
            if matches!(value, ValueSpec::Null) {
                clear_element_body(tree, elem, true)?;
                return Ok(());
            }
            expand_if_self_closing(tree, elem, false)?;
            let body_end = tree.children_of(elem).len().saturating_sub(1);
            let mut ed = BatchEditor::new(tree);
            strip_element_interior_tag_ws(&mut ed, elem);
            let repl = if escaped.is_empty() {
                Vec::new()
            } else {
                let tok = ed.alloc_synth_token(TokenKind::TEXT, 0, &escaped, &[], &[])?;
                vec![ChildId::node(ed.alloc_synth_node(
                    SyntaxKind::XML_TEXT,
                    0,
                    0,
                    &[ChildId::token(tok)?],
                )?)?]
            };
            ed.splice_children(elem, 1..body_end, repl);
            ed.commit()?;
            return Ok(());
        }

        let ValueSpec::Object(members) = value else {
            return Err(EditError::UnspellableValue);
        };
        let depth = element_depth(tree, elem);
        let elem_scope = effective_scope_at(tree, elem, true)?;
        let preserve = XmlElement::has_xml_space_preserve(tree, elem);
        validate_object_members_spec(&members, &elem_scope, depth, preserve)?;
        if members.is_empty() {
            clear_element_body(tree, elem, false)?;
            return Ok(());
        }

        let child_ctx = XmlBuildCtx::for_elem_insert(tree, elem, false);
        expand_if_self_closing(tree, elem, child_ctx.multiline)?;
        let body_end = tree.children_of(elem).len().saturating_sub(1);
        let mut ed = BatchEditor::new(tree);
        ensure_open_tag_newline(&mut ed, elem, child_ctx.multiline, child_ctx.nl)?;
        if child_ctx.multiline
            && let Some(close_tag) = element_close_tag(ed.tree(), elem)
            && let Some(clt) = ed.tree().first_token(close_tag)
        {
            let own_ind = leading_indent_bytes(ed.tree(), elem);
            let mut cl = Vec::new();
            push_indent_trivia(&mut ed, &own_ind, &mut cl)?;
            ed.set_lead(close_tag, clt, cl);
        }
        let mut built = Vec::new();
        for (k, v) in &members {
            build_xml_member_elements(&mut ed, k, v, &child_ctx, &elem_scope, depth, &mut built)?;
        }
        ed.splice_children(elem, 1..body_end, built);
        ed.commit()?;
        Ok(())
    }

    fn replace_raw(&self, tree: &mut CstTree, target: ChildId, raw: &str) -> Result<(), EditError> {
        let elem = resolve_element_node(tree, target)?;
        let (parent, slot) = node_parent_and_slot(tree, elem)?;
        let anc_scope = effective_scope_at(tree, elem, false)?;
        let base_depth = element_depth(tree, elem);
        let (parsed, elem_in_parsed) = parse_raw_xml_element(raw, &anc_scope)?;
        if base_depth + subtree_height(&parsed, elem_in_parsed) - 1 > MAX_XML_DEPTH {
            return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
        }
        let target_indent = leading_indent_bytes(tree, elem);
        let (lead, trail) = node_outer_trivia(tree, elem);
        let mut ed = BatchEditor::new(tree);
        let new_elem = clone_parsed_xml_element(
            &mut ed,
            &parsed,
            elem_in_parsed,
            &target_indent,
            &lead,
            &trail,
        )?;
        ed.replace_subtree(parent, slot, ChildId::node(new_elem)?);
        ed.commit()?;
        Ok(())
    }

    fn insert(
        &self,
        tree: &mut CstTree,
        container: ChildId,
        pos: Position,
        spec: InsertSpec,
    ) -> Result<NodeId, EditError> {
        if container.as_node() == Some(tree.root())
            && tree.is_kind(tree.root(), SyntaxKind::XML_DOCUMENT)
        {
            return Err(EditError::RootShape);
        }
        let target_elem = resolve_element_node(tree, container)?;
        match spec {
            InsertSpec::Item(value) => insert_repeated_item(tree, target_elem, pos, value),
            InsertSpec::Member { key, value } => {
                insert_member_into_elem(tree, target_elem, pos, &key, value)
            }
            InsertSpec::Raw(raw) => insert_raw_into_elem(tree, target_elem, pos, &raw),
        }
    }

    fn delete(
        &self,
        tree: &mut CstTree,
        target: ChildId,
        policy: CommentPolicy,
    ) -> Result<DeleteOutcome, EditError> {
        if let Some(attr_nid) = target
            .as_node()
            .filter(|&n| tree.is_kind(n, SyntaxKind::XML_ATTR))
        {
            delete_attr_node(tree, attr_nid)?;
            return Ok(DeleteOutcome::default());
        }
        let (parent, child_idx, elem) = resolve_xml_entry_in_container(tree, target)?;
        let deleted_first_token = tree.first_token(elem);
        let hoisted = compute_hoisted_comment(tree, parent, child_idx, elem, policy);
        let mut ed = BatchEditor::new(tree);
        apply_hoisted_comment(&mut ed, hoisted.as_ref());
        ed.remove_child(parent, child_idx);
        ed.commit()?;
        Ok(DeleteOutcome {
            deleted_first_token,
            hoisted,
        })
    }

    fn rename(&self, tree: &mut CstTree, target: ChildId, new_key: &str) -> Result<(), EditError> {
        if !is_valid_qname(new_key) {
            return Err(EditError::BadName);
        }
        if let Some(attr_nid) = target
            .as_node()
            .filter(|&n| tree.is_kind(n, SyntaxKind::XML_ATTR))
        {
            return rename_attr_node(tree, attr_nid, new_key);
        }
        let elem = resolve_element_node(tree, target)?;
        validate_qname_in_scope(new_key, &effective_scope_at(tree, elem, true)?)?;
        let open_tag = XmlElement::tag_node(tree, elem).ok_or(EditError::InvalidTarget)?;
        let open_name = element_open_name_token(tree, elem).ok_or(EditError::InvalidTarget)?;
        let close_pair = element_close_tag(tree, elem).zip(element_close_name_token(tree, elem));
        let mut ed = BatchEditor::new(tree);
        ed.replace_token_bytes_in(open_tag, open_name, new_key.as_bytes().to_vec());
        if let Some((ct, nt)) = close_pair {
            ed.replace_token_bytes_in(ct, nt, new_key.as_bytes().to_vec());
        }
        ed.commit()?;
        Ok(())
    }

    fn reorder(
        &self,
        tree: &mut CstTree,
        container: ChildId,
        new_order: &[usize],
    ) -> Result<(), EditError> {
        let elem = resolve_element_node(tree, container)?;
        let direct: Vec<(usize, NodeId)> = XmlElement::child_elements(tree, elem).collect();
        let repeated =
            same_name_siblings(tree, elem).filter(|(_, s)| s.len() >= 2 && s[0].1 == elem);
        let (parent, slots) = if let Some((p, sibs)) = repeated
            && sibs.len() == new_order.len()
        {
            (p, sibs)
        } else if direct.len() == new_order.len() {
            (elem, direct)
        } else {
            return Err(EditError::InvalidTarget);
        };
        if slots.is_empty() {
            return Ok(());
        }
        validate_permutation(slots.len(), new_order)?;
        let slot_idxs: Vec<usize> = slots.iter().map(|&(i, _)| i).collect();
        let reordered: Vec<NodeId> = new_order.iter().map(|&o| slots[o].1).collect();
        let mut ed = BatchEditor::new(tree);
        splice_reordered_slots(&mut ed, parent, &slot_idxs, &reordered)?;
        ed.commit()?;
        Ok(())
    }

    fn move_node(
        &self,
        tree: &mut CstTree,
        src: ChildId,
        dst_container: ChildId,
        pos: Position,
        policy: CommentPolicy,
    ) -> Result<DeleteOutcome, EditError> {
        move_xml_element(tree, src, dst_container, pos, policy)
    }

    fn set_fact(
        &self,
        tree: &mut CstTree,
        target: ChildId,
        fact: FactEdit,
    ) -> Result<(), EditError> {
        match fact {
            FactEdit::HeadComment(ref s)
            | FactEdit::InlineComment(ref s)
            | FactEdit::FooterComment(ref s) => {
                validate_xml_comment(s)?;
                let sel = match fact {
                    FactEdit::HeadComment(_) => FactSelector::HeadComment,
                    FactEdit::InlineComment(_) => FactSelector::InlineComment,
                    _ => FactSelector::FooterComment,
                };
                mutate_xml_comment(tree, target, sel, Some(s))
            }
            FactEdit::XmlAttr { name, value } => set_xml_attr_fact(tree, target, &name, &value),
            FactEdit::XmlNs { prefix, uri } => {
                mutate_xml_ns_fact(tree, target, &prefix, Some(&uri))
            }
            FactEdit::XmlPi { target: t, data } => set_xml_pi_fact(tree, target, &t, &data),
            FactEdit::YamlTag(_) | FactEdit::YamlAnchor(_) => Err(EditError::UnspellableValue),
        }
    }

    fn delete_fact(
        &self,
        tree: &mut CstTree,
        target: ChildId,
        selector: FactSelector,
    ) -> Result<(), EditError> {
        match selector {
            FactSelector::HeadComment
            | FactSelector::InlineComment
            | FactSelector::FooterComment => mutate_xml_comment(tree, target, selector, None),
            FactSelector::XmlAttr(name) => delete_xml_attr_fact(tree, target, &name),
            FactSelector::XmlNs(prefix) => mutate_xml_ns_fact(tree, target, &prefix, None),
            FactSelector::XmlPi(pi_target) => delete_xml_pi_fact(tree, target, &pi_target),
            FactSelector::YamlTag | FactSelector::YamlAnchor => Err(EditError::UnspellableValue),
        }
    }

    fn flow_to_block(
        &self,
        tree: &mut CstTree,
        target: ChildId,
        indent: usize,
        tab: bool,
    ) -> Result<(), EditError> {
        let elem = resolve_element_node(tree, target)?;
        let step = make_indent_step(indent, tab);
        let base_indent = leading_indent_bytes(tree, elem);
        let nl = detect_newline_with_ancestors(tree, elem);
        reflow_element_block(tree, elem, &base_indent, &step, nl)
    }

    fn block_to_flow(&self, tree: &mut CstTree, target: ChildId) -> Result<(), EditError> {
        compact_element_flow(tree, resolve_element_node(tree, target)?)
    }

    fn reflow_root(&self, tree: &mut CstTree, indent: usize, tab: bool) -> Result<(), EditError> {
        let Some(re) = root_element(tree) else {
            return Ok(());
        };
        self.flow_to_block(tree, ChildId::node(re)?, indent, tab)
    }
}

fn clear_element_body(tree: &mut CstTree, elem: NodeId, strip_ws: bool) -> Result<(), EditError> {
    if !XmlElement::is_self_closing(tree, elem) {
        let body_end = tree.children_of(elem).len().saturating_sub(1);
        let mut ed = BatchEditor::new(tree);
        if body_end > 1 {
            ed.splice_children(elem, 1..body_end, Vec::new());
        }
        if strip_ws {
            strip_element_interior_tag_ws(&mut ed, elem);
        }
        ed.commit()?;
    }
    Ok(())
}

fn validate_value_spec(
    value: &ValueSpec,
    scope: &EffectiveNsScope,
    parent_depth: usize,
    preserve_space: bool,
) -> Result<(), EditError> {
    match value {
        ValueSpec::Null | ValueSpec::Bool(_) | ValueSpec::Int(_) => Ok(()),
        ValueSpec::Float(f) if f.is_finite() => Ok(()),
        ValueSpec::String(s) if s.chars().all(is_xml_char) => Ok(()),
        ValueSpec::Raw(raw) => {
            parse_raw_xml_body(raw, scope, parent_depth, preserve_space).map(|_| ())
        }
        ValueSpec::Object(sub) => {
            validate_object_members_spec(sub, scope, parent_depth + 1, preserve_space)
        }
        _ => Err(EditError::UnspellableValue),
    }
}

fn validate_qname_in_scope(qname: &str, scope: &EffectiveNsScope) -> Result<(), EditError> {
    if !is_valid_qname(qname) {
        return Err(EditError::BadName);
    }
    let (pfx, _) = NamespaceTable::split_qname(qname.as_bytes());
    if !pfx.is_empty() && (pfx == b"xmlns" || scope.resolve_prefix(pfx).is_none()) {
        return Err(EditError::BadName);
    }
    Ok(())
}

fn validate_member_value(
    value: &ValueSpec,
    scope: &EffectiveNsScope,
    depth: usize,
    preserve: bool,
) -> Result<(), EditError> {
    match value {
        ValueSpec::Array(items) => {
            if items.is_empty() {
                return Err(EditError::EmptyMarkupArray);
            }
            items
                .iter()
                .try_for_each(|it| validate_value_spec(it, scope, depth, preserve))
        }
        other => validate_value_spec(other, scope, depth, preserve),
    }
}

fn validate_object_members_spec(
    members: &[(String, ValueSpec)],
    scope: &EffectiveNsScope,
    depth: usize,
    preserve: bool,
) -> Result<(), EditError> {
    if members.is_empty() {
        return Ok(());
    }
    if depth >= MAX_XML_DEPTH {
        return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
    }
    for (k, v) in members {
        validate_qname_in_scope(k, scope)?;
        validate_member_value(v, scope, depth, preserve)?;
    }
    Ok(())
}

fn resolve_xml_entry_in_container(
    tree: &CstTree,
    cid: ChildId,
) -> Result<(NodeId, usize, NodeId), EditError> {
    if let Some(nid) = cid
        .as_node()
        .filter(|&n| tree.is_kind(n, SyntaxKind::XML_ATTR))
    {
        let (tag, idx) = node_parent_and_slot(tree, nid)?;
        return Ok((tag, idx, nid));
    }
    let elem = resolve_element_node(tree, cid)?;
    let (parent, idx) = node_parent_and_slot(tree, elem)?;
    if !tree.is_kind(parent, SyntaxKind::XML_ELEMENT) {
        return Err(EditError::InvalidTarget);
    }
    Ok((parent, idx, elem))
}

fn resolve_xml_insert_index(
    tree: &CstTree,
    container: NodeId,
    pos: Position,
) -> Result<usize, EditError> {
    if !tree.is_kind(container, SyntaxKind::XML_ELEMENT) {
        return Err(EditError::InvalidTarget);
    }
    if XmlElement::is_self_closing(tree, container) {
        return match pos {
            Position::First | Position::Last | Position::At(0) => Ok(1),
            Position::At(_) => Err(EditError::NotFound),
            Position::Before(_) | Position::After(_) => Err(EditError::InvalidTarget),
        };
    }
    let elems: Vec<usize> = XmlElement::child_elements(tree, container)
        .map(|(i, _)| i)
        .collect();
    let end_slot = elems
        .last()
        .map_or(tree.children_of(container).len().saturating_sub(1), |&i| {
            i + 1
        });
    let first_slot = elems.first().copied().unwrap_or(1);
    resolve_position_in_slots(tree, &elems, first_slot, end_slot, pos, |t, a| {
        let anc_cid = ChildId::node(resolve_element_node(t, a)?)?;
        t.children_of(container)
            .iter()
            .position(|&c| c == anc_cid)
            .ok_or(EditError::InvalidTarget)
    })
}

fn set_element_array(
    tree: &mut CstTree,
    elem: NodeId,
    items: &[ValueSpec],
) -> Result<(), EditError> {
    if items.is_empty() {
        return Err(EditError::EmptyMarkupArray);
    }
    if items.iter().any(|v| matches!(v, ValueSpec::Array(_))) {
        return Err(EditError::UnspellableValue);
    }
    let (parent, sibs) = same_name_siblings(tree, elem).ok_or(EditError::RootShape)?;
    let tag_owned = String::from(
        core::str::from_utf8(element_tag_name(tree, elem).ok_or(EditError::InvalidTarget)?)
            .map_err(|_| EditError::InvalidTarget)?,
    );
    let depth = element_depth(tree, elem);
    let parent_scope = effective_scope_at(tree, parent, true)?;
    let ctx = XmlBuildCtx::for_children_of(tree, parent);
    for item in items {
        validate_value_spec(item, &parent_scope, depth - 1, ctx.preserve_space)?;
    }

    let (first_lead, last_trail) = node_outer_trivia(tree, elem);
    let replace_group = sibs.len() >= 2 && sibs[0].1 == elem;
    let first_slot = sibs
        .iter()
        .find(|&&(_, n)| n == elem)
        .map(|&(i, _)| i)
        .ok_or(EditError::NotFound)?;

    let mut ed = BatchEditor::new(tree);
    let mut built = Vec::with_capacity(items.len());
    for (i, item) in items.iter().enumerate() {
        let lead = if i == 0 {
            first_lead.clone()
        } else if ctx.multiline {
            let mut v = Vec::new();
            push_indent_trivia(&mut ed, &ctx.indent, &mut v)?;
            v
        } else {
            Vec::new()
        };
        let trail = if i + 1 == items.len() {
            last_trail.clone()
        } else if ctx.multiline {
            vec![ed.nl(ctx.nl)?]
        } else {
            Vec::new()
        };
        built.push(ChildId::node(build_xml_element(
            &mut ed,
            &tag_owned,
            item,
            &ctx,
            &parent_scope,
            &lead,
            &trail,
            depth - 1,
        )?)?);
    }
    if replace_group {
        for &(slot, _) in sibs[1..].iter().rev() {
            ed.remove_child(parent, slot);
        }
    }
    ed.splice_children(parent, first_slot..first_slot + 1, built);
    ed.commit()?;
    Ok(())
}

fn insert_repeated_item(
    tree: &mut CstTree,
    target_elem: NodeId,
    pos: Position,
    value: ValueSpec,
) -> Result<NodeId, EditError> {
    if matches!(value, ValueSpec::Array(_)) {
        return Err(EditError::UnspellableValue);
    }
    let (parent, sibs) = same_name_siblings(tree, target_elem).ok_or(EditError::RootShape)?;
    let first_slot = sibs.first().ok_or(EditError::NotFound)?.0;
    let last_slot = sibs.last().ok_or(EditError::NotFound)?.0;
    let tag_name = String::from(
        core::str::from_utf8(element_tag_name(tree, target_elem).ok_or(EditError::InvalidTarget)?)
            .map_err(|_| EditError::InvalidTarget)?,
    );
    let depth = element_depth(tree, target_elem);
    let parent_scope = effective_scope_at(tree, parent, true)?;
    let ctx = XmlBuildCtx::for_children_of(tree, parent);
    validate_value_spec(&value, &parent_scope, depth - 1, ctx.preserve_space)?;

    let sib_slots: Vec<usize> = sibs.iter().map(|&(i, _)| i).collect();
    let insert_idx =
        resolve_position_in_slots(tree, &sib_slots, first_slot, last_slot + 1, pos, |t, a| {
            let an = resolve_element_node(t, a)?;
            sibs.iter()
                .find(|&&(_, n)| n == an)
                .map(|&(i, _)| i)
                .ok_or(EditError::InvalidTarget)
        })?;
    let mut ed = BatchEditor::new(tree);
    let (lead, trail) = child_outer_trivia(&mut ed, &ctx)?;
    let new_elem = build_xml_element(
        &mut ed,
        &tag_name,
        &value,
        &ctx,
        &parent_scope,
        &lead,
        &trail,
        depth - 1,
    )?;
    ed.insert_child(parent, insert_idx, ChildId::node(new_elem)?);
    ed.commit()?;
    Ok(new_elem)
}

fn insert_member_into_elem(
    tree: &mut CstTree,
    parent: NodeId,
    pos: Position,
    key: &str,
    value: ValueSpec,
) -> Result<NodeId, EditError> {
    let depth = element_depth(tree, parent);
    if depth >= MAX_XML_DEPTH {
        return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
    }
    let parent_scope = effective_scope_at(tree, parent, true)?;
    validate_qname_in_scope(key, &parent_scope)?;
    validate_member_value(
        &value,
        &parent_scope,
        depth,
        XmlElement::has_xml_space_preserve(tree, parent),
    )?;

    let insert_idx = resolve_xml_insert_index(tree, parent, pos)?;
    let child_ctx = XmlBuildCtx::for_elem_insert(tree, parent, has_text_or_cdata(tree, parent));
    expand_if_self_closing(tree, parent, child_ctx.multiline)?;

    let mut ed = BatchEditor::new(tree);
    ensure_open_tag_newline(&mut ed, parent, child_ctx.multiline, child_ctx.nl)?;
    ensure_prev_child_newline(
        &mut ed,
        parent,
        insert_idx,
        child_ctx.multiline,
        child_ctx.nl,
    )?;
    let mut built_cids = Vec::new();
    let first_node = build_xml_member_elements(
        &mut ed,
        key,
        &value,
        &child_ctx,
        &parent_scope,
        depth,
        &mut built_cids,
    )?;
    ed.splice_children(parent, insert_idx..insert_idx, built_cids);
    ed.commit()?;
    Ok(first_node)
}

fn insert_raw_into_elem(
    tree: &mut CstTree,
    parent: NodeId,
    pos: Position,
    raw: &str,
) -> Result<NodeId, EditError> {
    let depth = element_depth(tree, parent);
    if depth >= MAX_XML_DEPTH {
        return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
    }
    let parent_scope = effective_scope_at(tree, parent, true)?;
    let insert_idx = resolve_xml_insert_index(tree, parent, pos)?;
    let (parsed, elem_in_parsed) = parse_raw_xml_element(raw, &parent_scope)?;
    if depth + subtree_height(&parsed, elem_in_parsed) > MAX_XML_DEPTH {
        return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
    }
    let child_ctx = XmlBuildCtx::for_elem_insert(tree, parent, has_text_or_cdata(tree, parent));
    expand_if_self_closing(tree, parent, child_ctx.multiline)?;

    let mut ed = BatchEditor::new(tree);
    let (lead, trail) = child_outer_trivia(&mut ed, &child_ctx)?;
    let new_elem = clone_parsed_xml_element(
        &mut ed,
        &parsed,
        elem_in_parsed,
        &child_ctx.indent,
        &lead,
        &trail,
    )?;
    ensure_open_tag_newline(&mut ed, parent, child_ctx.multiline, child_ctx.nl)?;
    ensure_prev_child_newline(
        &mut ed,
        parent,
        insert_idx,
        child_ctx.multiline,
        child_ctx.nl,
    )?;
    ed.insert_child(parent, insert_idx, ChildId::node(new_elem)?);
    ed.commit()?;
    Ok(new_elem)
}

/// Moves `src` element into `dst_container` at `pos` with Δ-indent shifting, `xml:space`
/// boundary preservation, and the mandatory W3C Namespaces in XML 1.0 fixup pass.
fn move_xml_element(
    tree: &mut CstTree,
    src_cid: ChildId,
    dst_cid: ChildId,
    pos: Position,
    policy: CommentPolicy,
) -> Result<DeleteOutcome, EditError> {
    let (src_parent, src_idx, src_elem) = resolve_xml_entry_in_container(tree, src_cid)?;
    let dst_elem = resolve_element_node(tree, dst_cid)?;
    if tree.is_ancestor_of(src_elem, dst_elem) {
        return Err(EditError::InvalidTarget);
    }
    let dst_depth = element_depth(tree, dst_elem);
    if dst_depth + subtree_height(tree, src_elem) > MAX_XML_DEPTH {
        return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
    }
    let insert_idx = resolve_xml_insert_index(tree, dst_elem, pos)?;
    if src_parent == dst_elem && (insert_idx == src_idx || insert_idx == src_idx + 1) {
        return Ok(DeleteOutcome::default());
    }

    let ns_needs = snapshot_subtree_ns_needs(tree, src_elem)?;
    let dst_scope = effective_scope_at(tree, dst_elem, true)?;
    let mut fixups = compute_ns_fixup_decls(&ns_needs, &dst_scope);

    let src_preserve = XmlElement::has_xml_space_preserve(tree, src_elem);
    let dst_preserve = XmlElement::has_xml_space_preserve(tree, dst_elem);
    if XmlElement::explicit_xml_space(tree, src_elem).is_none() && src_preserve != dst_preserve {
        fixups.push((
            b"xml:space".to_vec(),
            if src_preserve {
                b"preserve".to_vec()
            } else {
                b"default".to_vec()
            },
        ));
    }

    // Pre-validate the moved element's tag with fixup declarations in `dst_scope`.
    {
        let tag_name = element_tag_name(tree, src_elem).ok_or(EditError::InvalidTarget)?;
        let mut merged_attrs = extract_element_attrs(tree, src_elem)?;
        for (fx_name, fx_val) in &fixups {
            if let Some(slot) = merged_attrs.iter_mut().find(|(n, _)| n == fx_name) {
                slot.1 = fx_val.clone();
            } else {
                merged_attrs.push((fx_name.clone(), fx_val.clone()));
            }
        }
        validate_tag_with_attrs(&dst_scope, tag_name, &merged_attrs)?;
    }

    let deleted_first_token = tree.first_token(src_elem);
    let hoisted = compute_hoisted_comment(tree, src_parent, src_idx, src_elem, policy);
    let src_indent = leading_indent_bytes(tree, src_elem);
    let dst_multiline = !dst_preserve
        && !has_text_or_cdata(tree, dst_elem)
        && (is_multiline_interior(tree, dst_elem)
            || XmlElement::is_self_closing(tree, dst_elem)
            || is_multiline_interior(tree, tree.root()));
    let dst_nl = detect_newline_with_ancestors(tree, dst_elem);
    let dst_indent = if dst_multiline {
        detect_child_indent(tree, dst_elem)
    } else {
        Vec::new()
    };
    let delta = dst_indent.len() as isize - src_indent.len() as isize;

    let (src_lead, src_trail) = node_outer_trivia(tree, src_elem);
    let split = classify_item_leading(&src_lead);
    let attached = if policy == CommentPolicy::PreserveDetached && split.has_detached_comment {
        &src_lead[split.detached_end..]
    } else {
        &src_lead[..]
    };
    let attached_prefix = attached[..strip_trailing_hws_len(attached)].to_vec();

    expand_if_self_closing(tree, dst_elem, dst_multiline)?;

    let mut ed = BatchEditor::new(tree);
    let mut new_lead = clone_trivia_self(&mut ed, &attached_prefix)?;
    if dst_multiline {
        push_indent_trivia(&mut ed, &dst_indent, &mut new_lead)?;
    }

    let (mut new_trail, mut has_nl_tr) = (Vec::new(), false);
    for &p in &src_trail {
        if p.kind() == TriviaKind::Newline {
            if !dst_preserve {
                has_nl_tr = true;
                new_trail.push(ed.nl(dst_nl)?);
            }
        } else {
            let b = ed.tree().trivia_bytes(p).to_vec();
            new_trail.push(ed.make_synth_trivia(p.kind(), &b)?);
        }
    }
    if dst_multiline && !has_nl_tr {
        new_trail.push(ed.nl(dst_nl)?);
    }

    let moved_elem = clone_subtree(&mut ed, None, src_elem, None, &new_lead, &new_trail)?;
    if delta != 0 {
        shift_xml_subtree_indent(&mut ed, moved_elem, delta, true)?;
    }
    if !fixups.is_empty()
        && let Some(moved_tag) = XmlElement::tag_node(ed.tree(), moved_elem)
    {
        let mut attr_specs = Vec::with_capacity(fixups.len());
        for (fx_name, fx_val) in &fixups {
            attr_specs.push((
                fx_name.as_slice(),
                core::str::from_utf8(fx_val).map_err(|_| EditError::SyntaxError)?,
            ));
        }
        set_or_insert_attrs_on_tag(&mut ed, moved_tag, &attr_specs)?;
    }

    apply_hoisted_comment(&mut ed, hoisted.as_ref());
    ensure_open_tag_newline(&mut ed, dst_elem, dst_multiline, dst_nl)?;
    ensure_prev_child_newline(&mut ed, dst_elem, insert_idx, dst_multiline, dst_nl)?;

    let moved_cid = ChildId::node(moved_elem)?;
    if src_parent == dst_elem && insert_idx < src_idx {
        ed.remove_child(src_parent, src_idx);
        ed.insert_child(dst_elem, insert_idx, moved_cid);
    } else {
        ed.insert_child(dst_elem, insert_idx, moved_cid);
        ed.remove_child(src_parent, src_idx);
    }
    ed.commit()?;

    let final_dst_scope = effective_scope_at(tree, dst_elem, true)?;
    validate_subtree_namespaces(tree, moved_elem, &final_dst_scope, dst_depth + 1)?;
    Ok(DeleteOutcome {
        deleted_first_token,
        hoisted,
    })
}
