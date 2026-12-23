//! XML 1.0 + Namespaces [`CstEditDriver`] implementation: path resolution, repeated-element
//! virtual array operations, and Δ-indent + namespace-fixup `move_node`.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use super::build::{
    ElemOuterTrivia, XmlBuildCtx, build_xml_element, child_outer_trivia, clone_parsed_xml_element,
    ensure_open_tag_newline, ensure_prev_child_newline, expand_if_self_closing,
    format_xml_scalar_for_text, parse_raw_xml_body, parse_raw_xml_element,
    set_or_insert_attrs_on_tag, shift_xml_subtree_indent,
};
use super::facts::{
    delete_attr_node, delete_xml_attr_fact, delete_xml_ns_fact, delete_xml_pi_fact,
    mutate_xml_comment, rename_attr_node, set_attr_node_value, set_xml_attr_fact, set_xml_ns_fact,
    set_xml_pi_fact,
};
use super::format::{
    compact_element_flow, convert_xml_to_json, has_text_or_cdata, reflow_element_block,
    strip_element_interior_tag_ws,
};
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
    apply_hoisted_comment, clone_subtree, compute_hoisted_comment, detect_newline_with_ancestors,
    push_indent_trivia, resolve_position_in_slots, validate_permutation,
};
use crate::model::cst::layout::{EditError, XmlAttrList, XmlElement};
use crate::model::cst::source::SourceBuf;
use crate::model::cst::tree::{ChildId, CstTree, IndexKeyKind, NodeId, TriviaKind};
use crate::model::cst::trivia::{
    CommentPolicy, classify_item_leading, is_multiline_interior, leading_indent_bytes,
};
use crate::model::cst::{CstLimitError, FormatId, SyntaxKind, TokenKind};
use crate::model::facts::{FactMask, NamespaceTable, TreeFacts};

impl CstEditDriver for XmlCstAdapter {
    fn parse(&self, src: SourceBuf) -> Result<CstTree, EditError> {
        parse_xml_cst(src)
    }

    fn validate_bytes(&self, bytes: &[u8]) -> Result<(), EditError> {
        let src = SourceBuf::from_utf8(bytes.to_vec()).map_err(|_| EditError::InvalidResult)?;
        parse_xml_cst(src).map_err(|_| EditError::InvalidResult)?;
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
        tree.node(root)
            .filter(|n| n.syntax_kind() == SyntaxKind::XML_DOCUMENT)
            .map(|_| root)
    }

    fn resolve_step(
        &self,
        tree: &mut CstTree,
        cur: NodeId,
        step: EditStep<'_>,
    ) -> Result<NodeId, EditError> {
        let kind = tree
            .node(cur)
            .ok_or(EditError::InvalidTarget)?
            .syntax_kind();
        match (kind, step) {
            (SyntaxKind::XML_DOCUMENT, EditStep::Key(k)) => {
                let re = root_element(tree).ok_or(EditError::NotFound)?;
                if element_tag_name(tree, re) == Some(k.as_bytes()) {
                    Ok(re)
                } else {
                    Err(EditError::NotFound)
                }
            }
            (SyntaxKind::XML_DOCUMENT, EditStep::ExpandedName { uri, local }) => {
                let re = root_element(tree).ok_or(EditError::NotFound)?;
                let (e_uri, e_local) = expand_element_in_tree(tree, re)?;
                if e_local.as_slice() == local.as_bytes()
                    && e_uri.as_deref().unwrap_or(b"") == uri.as_bytes()
                {
                    Ok(re)
                } else {
                    Err(EditError::NotFound)
                }
            }
            (SyntaxKind::XML_ELEMENT, EditStep::Key(k)) => {
                let idx = tree
                    .find_child_indexed(cur, IndexKeyKind::ElementName, k.as_bytes(), |t, c| {
                        let nid = c.as_node()?;
                        (t.node(nid)?.syntax_kind() == SyntaxKind::XML_ELEMENT).then_some(())?;
                        element_tag_name(t, nid)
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
                    if e_local.as_slice() == local.as_bytes()
                        && e_uri.as_deref().unwrap_or(b"") == uri.as_bytes()
                    {
                        return Ok(child);
                    }
                }
                Err(EditError::NotFound)
            }
            (SyntaxKind::XML_ELEMENT, EditStep::Attr(name)) => {
                let tag = XmlElement::tag_node(tree, cur).ok_or(EditError::InvalidTarget)?;
                let (_, attr) = XmlAttrList::find_attr(tree, tag, name.as_bytes())
                    .ok_or(EditError::NotFound)?;
                Ok(attr)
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

    fn resolve_provenance_mut(
        &self,
        tree: &mut CstTree,
        prov: TapeProvenance,
        _allow_unshare: bool,
        _unshared: &mut Vec<crate::model::cst::driver::UnshareEvent>,
    ) -> Result<ChildId, EditError> {
        match prov {
            TapeProvenance::Direct(cid) => {
                if !tree.is_child_reachable_from_root(cid) {
                    return Err(EditError::NotFound);
                }
                Ok(cid)
            }
            TapeProvenance::XmlVirtualArray { parent, first_elem } => {
                if !tree.is_node_reachable_from_root(parent)
                    || !tree.is_node_reachable_from_root(first_elem)
                {
                    return Err(EditError::NotFound);
                }
                Ok(ChildId::node(first_elem)?)
            }
            _ => Err(EditError::InvalidTarget),
        }
    }

    fn set(&self, tree: &mut CstTree, target: ChildId, value: ValueSpec) -> Result<(), EditError> {
        // Support direct attribute value update via `EditStep::Attr`.
        if let Some(attr_nid) = target.as_node()
            && tree
                .node(attr_nid)
                .is_some_and(|n| n.syntax_kind() == SyntaxKind::XML_ATTR)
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
                if !XmlElement::is_self_closing(tree, elem) {
                    let body_end = tree.children_of(elem).len().saturating_sub(1);
                    let mut ed = BatchEditor::new(tree);
                    if body_end > 1 {
                        ed.splice_children(elem, 1..body_end, Vec::new());
                    }
                    strip_element_interior_tag_ws(&mut ed, elem);
                    ed.commit()?;
                }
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
                let txt =
                    ed.alloc_synth_node(SyntaxKind::XML_TEXT, 0, 0, &[ChildId::token(tok)?])?;
                vec![ChildId::node(txt)?]
            };
            ed.splice_children(elem, 1..body_end, repl);
            ed.commit()?;
            return Ok(());
        }

        // `ValueSpec::Object(members)`: validate all nested values BEFORE mutating `tree`.
        let ValueSpec::Object(members) = value else {
            return Err(EditError::UnspellableValue);
        };
        let depth = element_depth(tree, elem);
        let elem_scope = effective_scope_at(tree, elem, true)?;
        let preserve = XmlElement::has_xml_space_preserve(tree, elem);
        validate_object_members_spec(&members, &elem_scope, depth, preserve)?;

        if members.is_empty() {
            if !XmlElement::is_self_closing(tree, elem) {
                let body_end = tree.children_of(elem).len().saturating_sub(1);
                let mut ed = BatchEditor::new(tree);
                ed.splice_children(elem, 1..body_end, Vec::new());
                ed.commit()?;
            }
            return Ok(());
        }

        let was_self_closing = XmlElement::is_self_closing(tree, elem);
        let ctx = XmlBuildCtx::for_children_of(tree, elem);
        let use_multiline = !preserve && (ctx.multiline || was_self_closing);
        let child_ctx = XmlBuildCtx {
            indent: if use_multiline {
                detect_child_indent(tree, elem)
            } else {
                Vec::new()
            },
            step: ctx.step,
            nl: ctx.nl,
            multiline: use_multiline,
            preserve_space: preserve,
        };
        expand_if_self_closing(tree, elem, use_multiline)?;
        let body_end = tree.children_of(elem).len().saturating_sub(1);
        let mut ed = BatchEditor::new(tree);
        ensure_open_tag_newline(&mut ed, elem, use_multiline, child_ctx.nl)?;
        if use_multiline
            && let Some(close_tag) = element_close_tag(ed.tree(), elem)
            && let Some(clt) = ed.tree().first_token(close_tag)
        {
            let own_ind = leading_indent_bytes(ed.tree(), elem);
            let mut cl = Vec::new();
            push_indent_trivia(&mut ed, &own_ind, &mut cl)?;
            ed.replace_trivia_in(close_tag, clt, Some(cl), None);
        }
        let mut built = Vec::new();
        for (k, v) in &members {
            match v {
                ValueSpec::Array(items) => {
                    for item in items {
                        let outer = child_outer_trivia(&mut ed, &child_ctx)?;
                        let child = build_xml_element(
                            &mut ed,
                            k,
                            item,
                            &child_ctx,
                            &elem_scope,
                            outer,
                            depth,
                        )?;
                        built.push(ChildId::node(child)?);
                    }
                }
                other => {
                    let outer = child_outer_trivia(&mut ed, &child_ctx)?;
                    let child = build_xml_element(
                        &mut ed,
                        k,
                        other,
                        &child_ctx,
                        &elem_scope,
                        outer,
                        depth,
                    )?;
                    built.push(ChildId::node(child)?);
                }
            }
        }
        ed.splice_children(elem, 1..body_end, built);
        ed.commit()?;
        Ok(())
    }

    fn replace_raw(&self, tree: &mut CstTree, target: ChildId, raw: &str) -> Result<(), EditError> {
        let elem = resolve_element_node(tree, target)?;
        let parent = NodeId(tree.node(elem).ok_or(EditError::InvalidTarget)?.parent);
        let elem_cid = ChildId::node(elem)?;
        let slot = tree
            .children_of(parent)
            .iter()
            .position(|&c| c == elem_cid)
            .ok_or(EditError::NotFound)?;
        let anc_scope = effective_scope_at(tree, elem, false)?;
        let base_depth = element_depth(tree, elem);
        let (parsed, elem_in_parsed) = parse_raw_xml_element(raw, &anc_scope)?;
        if base_depth + subtree_height(&parsed, elem_in_parsed) - 1 > MAX_XML_DEPTH {
            return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
        }

        let target_indent = leading_indent_bytes(tree, elem);
        let lead = tree
            .first_token(elem)
            .map(|t| tree.leading_trivia(t).to_vec())
            .unwrap_or_default();
        let trail = tree
            .last_token(elem)
            .map(|t| tree.trailing_trivia(t).to_vec())
            .unwrap_or_default();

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
            && tree
                .node(tree.root())
                .is_some_and(|n| n.syntax_kind() == SyntaxKind::XML_DOCUMENT)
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
        if let Some(attr_nid) = target.as_node()
            && tree
                .node(attr_nid)
                .is_some_and(|n| n.syntax_kind() == SyntaxKind::XML_ATTR)
        {
            delete_attr_node(tree, attr_nid)?;
            return Ok(DeleteOutcome::default());
        }
        let (parent, child_idx, elem) = resolve_xml_entry_in_container(tree, target)?;
        let deleted_first_token = tree.first_token(elem);
        let hoisted = compute_hoisted_comment(tree, parent, child_idx, elem, policy);

        let mut ed = BatchEditor::new(tree);
        apply_hoisted_comment(&mut ed, hoisted.as_ref());
        ed.splice_children(parent, child_idx..child_idx + 1, Vec::new());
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
        if let Some(attr_nid) = target.as_node()
            && tree
                .node(attr_nid)
                .is_some_and(|n| n.syntax_kind() == SyntaxKind::XML_ATTR)
        {
            return rename_attr_node(tree, attr_nid, new_key);
        }
        let elem = resolve_element_node(tree, target)?;
        let (pfx, _) = NamespaceTable::split_qname(new_key.as_bytes());
        if !pfx.is_empty() {
            if pfx == b"xmlns" {
                return Err(EditError::BadName);
            }
            let scope = effective_scope_at(tree, elem, true)?;
            if scope.resolve_prefix(pfx).is_none() {
                return Err(EditError::BadName);
            }
        }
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
        let direct_elems: Vec<(usize, NodeId)> = XmlElement::child_elements(tree, elem).collect();
        let repeated_group =
            same_name_siblings(tree, elem).filter(|(_, sibs)| sibs.len() >= 2 && sibs[0].1 == elem);

        let (parent, slots): (NodeId, Vec<(usize, NodeId)>) = if let Some((p, sibs)) =
            repeated_group
            && sibs.len() == new_order.len()
        {
            (p, sibs)
        } else if direct_elems.len() == new_order.len() {
            (elem, direct_elems)
        } else {
            return Err(EditError::InvalidTarget);
        };

        if slots.is_empty() {
            return Ok(());
        }
        validate_permutation(slots.len(), new_order)?;
        let mut new_kids = tree.children_of(parent).to_vec();
        for (pos, &(orig_idx, _)) in slots.iter().enumerate() {
            new_kids[orig_idx] = ChildId::node(slots[new_order[pos]].1)?;
        }
        let mut ed = BatchEditor::new(tree);
        ed.splice_children(parent, 0..new_kids.len(), new_kids);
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
            FactEdit::HeadComment(s) => {
                validate_xml_comment(&s)?;
                mutate_xml_comment(tree, target, FactSelector::HeadComment, Some(&s))
            }
            FactEdit::InlineComment(s) => {
                validate_xml_comment(&s)?;
                mutate_xml_comment(tree, target, FactSelector::InlineComment, Some(&s))
            }
            FactEdit::FooterComment(s) => {
                validate_xml_comment(&s)?;
                mutate_xml_comment(tree, target, FactSelector::FooterComment, Some(&s))
            }
            FactEdit::XmlAttr { name, value } => set_xml_attr_fact(tree, target, &name, &value),
            FactEdit::XmlNs { prefix, uri } => set_xml_ns_fact(tree, target, &prefix, &uri),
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
            FactSelector::XmlNs(prefix) => delete_xml_ns_fact(tree, target, &prefix),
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
        let step = if tab {
            b"\t".to_vec()
        } else {
            vec![b' '; indent.max(1)]
        };
        let base_indent = leading_indent_bytes(tree, elem);
        let nl = detect_newline_with_ancestors(tree, elem);
        reflow_element_block(tree, elem, &base_indent, &step, nl)
    }

    fn block_to_flow(&self, tree: &mut CstTree, target: ChildId) -> Result<(), EditError> {
        let elem = resolve_element_node(tree, target)?;
        compact_element_flow(tree, elem)
    }

    fn reflow_root(&self, tree: &mut CstTree, indent: usize, tab: bool) -> Result<(), EditError> {
        let Some(re) = root_element(tree) else {
            return Ok(());
        };
        self.flow_to_block(tree, ChildId::node(re)?, indent, tab)
    }

    fn convert_to(
        &self,
        tree: &CstTree,
        target_format: FormatId,
    ) -> Result<(Vec<u8>, FactMask), EditError> {
        match target_format {
            FormatId::Json => convert_xml_to_json(tree),
            _ => Err(EditError::InvalidTarget),
        }
    }
}

fn validate_value_spec(
    value: &ValueSpec,
    scope: &EffectiveNsScope,
    parent_depth: usize,
    preserve_space: bool,
) -> Result<(), EditError> {
    match value {
        ValueSpec::Null | ValueSpec::Bool(_) | ValueSpec::Int(_) => Ok(()),
        ValueSpec::Float(f) => {
            if f.is_finite() {
                Ok(())
            } else {
                Err(EditError::UnspellableValue)
            }
        }
        ValueSpec::String(s) => {
            if s.chars().all(is_xml_char) {
                Ok(())
            } else {
                Err(EditError::UnspellableValue)
            }
        }
        ValueSpec::Raw(raw) => {
            parse_raw_xml_body(raw, scope, parent_depth, preserve_space)?;
            Ok(())
        }
        ValueSpec::Array(_) => Err(EditError::UnspellableValue),
        ValueSpec::Object(sub) => {
            validate_object_members_spec(sub, scope, parent_depth + 1, preserve_space)
        }
    }
}

fn validate_object_members_spec(
    members: &[(String, ValueSpec)],
    scope: &EffectiveNsScope,
    depth: usize,
    preserve_space: bool,
) -> Result<(), EditError> {
    if members.is_empty() {
        return Ok(());
    }
    if depth >= MAX_XML_DEPTH {
        return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
    }
    for (k, v) in members {
        if !is_valid_qname(k) {
            return Err(EditError::BadName);
        }
        let (pfx, _) = NamespaceTable::split_qname(k.as_bytes());
        if !pfx.is_empty() && (pfx == b"xmlns" || scope.resolve_prefix(pfx).is_none()) {
            return Err(EditError::BadName);
        }
        match v {
            ValueSpec::Array(items) => {
                if items.is_empty() {
                    return Err(EditError::EmptyMarkupArray);
                }
                for item in items {
                    validate_value_spec(item, scope, depth, preserve_space)?;
                }
            }
            other => validate_value_spec(other, scope, depth, preserve_space)?,
        }
    }
    Ok(())
}

fn resolve_xml_entry_in_container(
    tree: &CstTree,
    cid: ChildId,
) -> Result<(NodeId, usize, NodeId), EditError> {
    if let Some(nid) = cid.as_node()
        && tree
            .node(nid)
            .is_some_and(|n| n.syntax_kind() == SyntaxKind::XML_ATTR)
    {
        let tag = NodeId(tree.node(nid).ok_or(EditError::InvalidTarget)?.parent);
        let idx = tree
            .children_of(tag)
            .iter()
            .position(|&c| c == cid)
            .ok_or(EditError::NotFound)?;
        return Ok((tag, idx, nid));
    }
    let elem = resolve_element_node(tree, cid)?;
    let parent = NodeId(tree.node(elem).ok_or(EditError::InvalidTarget)?.parent);
    if tree
        .node(parent)
        .is_none_or(|n| n.syntax_kind() != SyntaxKind::XML_ELEMENT)
    {
        return Err(EditError::InvalidTarget);
    }
    let elem_cid = ChildId::node(elem)?;
    let idx = tree
        .children_of(parent)
        .iter()
        .position(|&c| c == elem_cid)
        .ok_or(EditError::NotFound)?;
    Ok((parent, idx, elem))
}

fn resolve_xml_insert_index(
    tree: &CstTree,
    container: NodeId,
    pos: Position,
) -> Result<usize, EditError> {
    if tree
        .node(container)
        .is_none_or(|n| n.syntax_kind() != SyntaxKind::XML_ELEMENT)
    {
        return Err(EditError::InvalidTarget);
    }
    let kids = tree.children_of(container);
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
        .map_or(kids.len().saturating_sub(1), |&i| i + 1);
    let first_slot = elems.first().copied().unwrap_or(1);
    resolve_position_in_slots(tree, &elems, first_slot, end_slot, pos, |t, a| {
        let anchor = resolve_element_node(t, a)?;
        let anc_cid = ChildId::node(anchor)?;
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
    let tag_name =
        core::str::from_utf8(element_tag_name(tree, elem).ok_or(EditError::InvalidTarget)?)
            .map_err(|_| EditError::InvalidTarget)?;
    let tag_owned = String::from(tag_name);
    let depth = element_depth(tree, elem);
    let parent_scope = effective_scope_at(tree, parent, true)?;
    let ctx = XmlBuildCtx::for_children_of(tree, parent);
    for item in items {
        validate_value_spec(item, &parent_scope, depth - 1, ctx.preserve_space)?;
    }

    let first_lead = tree
        .first_token(elem)
        .map(|t| tree.leading_trivia(t).to_vec())
        .unwrap_or_default();
    let last_trail = tree
        .last_token(elem)
        .map(|t| tree.trailing_trivia(t).to_vec())
        .unwrap_or_default();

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
            vec![ed.make_synth_trivia(TriviaKind::Newline, ctx.nl)?]
        } else {
            Vec::new()
        };
        let n = build_xml_element(
            &mut ed,
            &tag_owned,
            item,
            &ctx,
            &parent_scope,
            ElemOuterTrivia { lead, trail },
            depth - 1,
        )?;
        built.push(ChildId::node(n)?);
    }

    if replace_group {
        // Remove extra group siblings from right to left before replacing the first slot.
        for &(slot, _) in sibs[1..].iter().rev() {
            ed.splice_children(parent, slot..slot + 1, Vec::new());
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
    let outer = child_outer_trivia(&mut ed, &ctx)?;
    let new_elem = build_xml_element(
        &mut ed,
        &tag_name,
        &value,
        &ctx,
        &parent_scope,
        outer,
        depth - 1,
    )?;
    ed.splice_children(
        parent,
        insert_idx..insert_idx,
        vec![ChildId::node(new_elem)?],
    );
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
    if !is_valid_qname(key) {
        return Err(EditError::BadName);
    }
    let depth = element_depth(tree, parent);
    if depth >= MAX_XML_DEPTH {
        return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
    }
    let parent_scope = effective_scope_at(tree, parent, true)?;
    let (pfx, _) = NamespaceTable::split_qname(key.as_bytes());
    if !pfx.is_empty() && (pfx == b"xmlns" || parent_scope.resolve_prefix(pfx).is_none()) {
        return Err(EditError::BadName);
    }

    let preserve = XmlElement::has_xml_space_preserve(tree, parent);
    let values: Vec<ValueSpec> = match value {
        ValueSpec::Array(items) => {
            if items.is_empty() {
                return Err(EditError::EmptyMarkupArray);
            }
            for item in &items {
                validate_value_spec(item, &parent_scope, depth, preserve)?;
            }
            items
        }
        other => {
            validate_value_spec(&other, &parent_scope, depth, preserve)?;
            vec![other]
        }
    };

    let was_empty = XmlElement::is_self_closing(tree, parent);
    let insert_idx = resolve_xml_insert_index(tree, parent, pos)?;
    let ctx = XmlBuildCtx::for_children_of(tree, parent);
    let use_multiline =
        !preserve && !has_text_or_cdata(tree, parent) && (ctx.multiline || was_empty);
    let child_ctx = XmlBuildCtx {
        indent: if use_multiline {
            detect_child_indent(tree, parent)
        } else {
            Vec::new()
        },
        step: ctx.step,
        nl: ctx.nl,
        multiline: use_multiline,
        preserve_space: preserve,
    };

    expand_if_self_closing(tree, parent, use_multiline)?;

    let mut ed = BatchEditor::new(tree);
    ensure_open_tag_newline(&mut ed, parent, use_multiline, child_ctx.nl)?;
    ensure_prev_child_newline(&mut ed, parent, insert_idx, use_multiline, child_ctx.nl)?;
    let mut built_nodes = Vec::with_capacity(values.len());
    let mut built_cids = Vec::with_capacity(values.len());
    for v in &values {
        let outer = child_outer_trivia(&mut ed, &child_ctx)?;
        let n = build_xml_element(&mut ed, key, v, &child_ctx, &parent_scope, outer, depth)?;
        built_nodes.push(n);
        built_cids.push(ChildId::node(n)?);
    }
    ed.splice_children(parent, insert_idx..insert_idx, built_cids);
    ed.commit()?;
    Ok(built_nodes[0])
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
    // Parse and depth-check BEFORE expanding `<parent/>` so failures leave `tree` untouched.
    let (parsed, elem_in_parsed) = parse_raw_xml_element(raw, &parent_scope)?;
    if depth + subtree_height(&parsed, elem_in_parsed) > MAX_XML_DEPTH {
        return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
    }

    let was_empty = XmlElement::is_self_closing(tree, parent);
    let preserve = XmlElement::has_xml_space_preserve(tree, parent);
    let ctx = XmlBuildCtx::for_children_of(tree, parent);
    let use_multiline =
        !preserve && !has_text_or_cdata(tree, parent) && (ctx.multiline || was_empty);
    let target_indent = if use_multiline {
        detect_child_indent(tree, parent)
    } else {
        Vec::new()
    };

    expand_if_self_closing(tree, parent, use_multiline)?;

    let mut ed = BatchEditor::new(tree);
    let mut lead = Vec::new();
    let mut trail = Vec::new();
    if use_multiline {
        push_indent_trivia(&mut ed, &target_indent, &mut lead)?;
        trail.push(ed.make_synth_trivia(TriviaKind::Newline, ctx.nl)?);
    }
    let new_elem = clone_parsed_xml_element(
        &mut ed,
        &parsed,
        elem_in_parsed,
        &target_indent,
        &lead,
        &trail,
    )?;
    ensure_open_tag_newline(&mut ed, parent, use_multiline, ctx.nl)?;
    ensure_prev_child_newline(&mut ed, parent, insert_idx, use_multiline, ctx.nl)?;
    ed.splice_children(
        parent,
        insert_idx..insert_idx,
        vec![ChildId::node(new_elem)?],
    );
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
    let moved_h = subtree_height(tree, src_elem);
    if dst_depth + moved_h > MAX_XML_DEPTH {
        return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
    }

    let insert_idx = resolve_xml_insert_index(tree, dst_elem, pos)?;
    if src_parent == dst_elem && (insert_idx == src_idx || insert_idx == src_idx + 1) {
        return Ok(DeleteOutcome::default());
    }

    // 1. Snapshot external namespace and `xml:space` dependencies BEFORE detaching `src_elem`.
    let ns_needs = snapshot_subtree_ns_needs(tree, src_elem)?;
    let dst_scope = effective_scope_at(tree, dst_elem, true)?;
    let mut fixups = compute_ns_fixup_decls(&ns_needs, &dst_scope);

    let src_preserve = XmlElement::has_xml_space_preserve(tree, src_elem);
    let dst_preserve = XmlElement::has_xml_space_preserve(tree, dst_elem);
    let src_has_explicit_space = XmlElement::explicit_xml_space(tree, src_elem).is_some();
    if !src_has_explicit_space && src_preserve != dst_preserve {
        let space_val = if src_preserve {
            b"preserve".to_vec()
        } else {
            b"default".to_vec()
        };
        fixups.push((b"xml:space".to_vec(), space_val));
    }

    // 2. Pre-validate the moved element's tag with fixup declarations in `dst_scope`.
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

    // 3. Compute Δ-indent and outer trivia (attached comments + inline comment preserved).
    let src_indent = leading_indent_bytes(tree, src_elem);
    let dst_was_empty = XmlElement::is_self_closing(tree, dst_elem);
    let dst_multiline = !dst_preserve
        && !has_text_or_cdata(tree, dst_elem)
        && (is_multiline_interior(tree, dst_elem)
            || dst_was_empty
            || is_multiline_interior(tree, tree.root()));
    let dst_nl = detect_newline_with_ancestors(tree, dst_elem);
    let dst_indent = if dst_multiline {
        detect_child_indent(tree, dst_elem)
    } else {
        Vec::new()
    };
    let delta = dst_indent.len() as isize - src_indent.len() as isize;

    let src_lead = tree
        .first_token(src_elem)
        .map(|t| tree.leading_trivia(t).to_vec())
        .unwrap_or_default();
    let split = classify_item_leading(&src_lead);
    let attached_slice = if policy == CommentPolicy::PreserveDetached && split.has_detached_comment
    {
        &src_lead[split.detached_end..]
    } else {
        &src_lead[..]
    };
    // Strip the final line's old indent from `attached_slice` so we can replace it with `dst_indent`.
    let mut keep_end = attached_slice.len();
    while keep_end > 0 && attached_slice[keep_end - 1].kind().is_horizontal_ws() {
        keep_end -= 1;
    }
    let attached_prefix = attached_slice[..keep_end].to_vec();

    let src_trail = tree
        .last_token(src_elem)
        .map(|t| tree.trailing_trivia(t).to_vec())
        .unwrap_or_default();

    expand_if_self_closing(tree, dst_elem, dst_multiline)?;

    let mut ed = BatchEditor::new(tree);
    let mut new_lead = Vec::new();
    for p in &attached_prefix {
        let bytes = ed.tree().trivia_bytes(*p).to_vec();
        new_lead.push(ed.make_synth_trivia(p.kind(), &bytes)?);
    }
    if dst_multiline {
        push_indent_trivia(&mut ed, &dst_indent, &mut new_lead)?;
    }

    let mut new_trail = Vec::new();
    let mut has_nl = false;
    for p in &src_trail {
        if p.kind() == TriviaKind::Newline {
            if !dst_preserve {
                has_nl = true;
                new_trail.push(ed.make_synth_trivia(TriviaKind::Newline, dst_nl)?);
            }
        } else {
            let bytes = ed.tree().trivia_bytes(*p).to_vec();
            new_trail.push(ed.make_synth_trivia(p.kind(), &bytes)?);
        }
    }
    if dst_multiline && !has_nl {
        new_trail.push(ed.make_synth_trivia(TriviaKind::Newline, dst_nl)?);
    }

    let moved_elem = clone_subtree(&mut ed, None, src_elem, None, &new_lead, &new_trail)?;
    if delta != 0 {
        shift_xml_subtree_indent(&mut ed, moved_elem, delta, true)?;
    }

    // 4. Apply mandatory namespace + `xml:space` fixups in one deterministic sorted splice.
    if !fixups.is_empty()
        && let Some(moved_tag) = XmlElement::tag_node(ed.tree(), moved_elem)
    {
        let mut attr_specs = Vec::with_capacity(fixups.len());
        for (fx_name, fx_val) in &fixups {
            let val_str = core::str::from_utf8(fx_val).map_err(|_| EditError::SyntaxError)?;
            attr_specs.push((fx_name.as_slice(), val_str));
        }
        set_or_insert_attrs_on_tag(&mut ed, moved_tag, &attr_specs)?;
    }

    // 5. Hoist detached comments from source, insert at destination, delete source.
    apply_hoisted_comment(&mut ed, hoisted.as_ref());
    ensure_open_tag_newline(&mut ed, dst_elem, dst_multiline, dst_nl)?;
    ensure_prev_child_newline(&mut ed, dst_elem, insert_idx, dst_multiline, dst_nl)?;

    if src_parent == dst_elem {
        if insert_idx > src_idx {
            ed.splice_children(
                dst_elem,
                insert_idx..insert_idx,
                vec![ChildId::node(moved_elem)?],
            );
            ed.splice_children(src_parent, src_idx..src_idx + 1, Vec::new());
        } else {
            ed.splice_children(src_parent, src_idx..src_idx + 1, Vec::new());
            ed.splice_children(
                dst_elem,
                insert_idx..insert_idx,
                vec![ChildId::node(moved_elem)?],
            );
        }
    } else {
        ed.splice_children(
            dst_elem,
            insert_idx..insert_idx,
            vec![ChildId::node(moved_elem)?],
        );
        ed.splice_children(src_parent, src_idx..src_idx + 1, Vec::new());
    }
    ed.commit()?;

    // 6. Post-move sanity verification of expanded-QName uniqueness & subtree namespaces.
    let final_dst_scope = effective_scope_at(tree, dst_elem, true)?;
    validate_subtree_namespaces(tree, moved_elem, &final_dst_scope, dst_depth + 1)?;
    Ok(DeleteOutcome {
        deleted_first_token,
        hoisted,
    })
}
