//! XML 1.0 + Namespaces [`CstEditDriver`] implementation: path resolution, repeated-element
//! virtual array operations, and Δ-indent + namespace-fixup `move_node`.

#![forbid(unsafe_code)]

use alloc::{string::String, vec, vec::Vec};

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
    CstEditDriver, DeleteOutcome, EditStep, FactEdit as FE, FactSelector as FS, InsertSpec,
    Position, ValueSpec as VS,
};
use crate::model::cst::editor::{BatchEditor, TapeProvenance};
use crate::model::cst::helpers::{
    apply_hoisted_comment, clone_subtree, clone_trivia_self, compute_hoisted_comment,
    detect_newline_with_ancestors, make_indent_step, node_outer_trivia, node_parent_and_slot,
    push_indent_trivia, resolve_position_in_slots, splice_reordered_slots, strip_trailing_hws_len,
    validate_permutation,
};
use crate::model::cst::layout::EditError as EE;
use crate::model::cst::source::SourceBuf;
use crate::model::cst::tree::{ChildId, CstTree, IndexKeyKind, NodeId, TriviaKind as TrK};
use crate::model::cst::trivia::{
    CommentPolicy, classify_item_leading, is_multiline_interior, leading_indent_bytes,
};
use crate::model::cst::{CstLimitError, SyntaxKind as SK, TokenKind as TK};
use crate::model::facts::{NamespaceTable, TreeFacts};

impl CstEditDriver for XmlCstAdapter {
    fn parse(&self, src: SourceBuf) -> Result<CstTree, EE> {
        parse_xml_cst(src)
    }

    fn validate_bytes(&self, bytes: &[u8]) -> Result<(), EE> {
        core::str::from_utf8(bytes).map_err(|_| EE::InvalidResult)?;
        Ok(())
    }

    fn project_tape<'t>(
        &self,
        tree: &'t CstTree,
    ) -> Result<(TreeTape<'t>, Option<TreeFacts>, Vec<TapeProvenance>), EE> {
        project_xml_tape(tree)
    }

    fn root_value_node(&self, tree: &CstTree) -> Option<NodeId> {
        let root = tree.root();
        tree.is_kind(root, SK::XML_DOCUMENT).then_some(root)
    }

    fn resolve_step(
        &self,
        tree: &mut CstTree,
        cur: NodeId,
        step: EditStep<'_>,
    ) -> Result<NodeId, EE> {
        match (tree.kind_of(cur).ok_or(EE::InvalidTarget)?, step) {
            (SK::XML_DOCUMENT, EditStep::Key(k)) => {
                let re = root_element(tree).ok_or(EE::NotFound)?;
                (element_tag_name(tree, re) == Some(k.as_bytes()))
                    .then_some(re)
                    .ok_or(EE::NotFound)
            }
            (SK::XML_DOCUMENT, EditStep::ExpandedName { uri, local }) => {
                let re = root_element(tree).ok_or(EE::NotFound)?;
                let (e_uri, e_local) = expand_element_in_tree(tree, re)?;
                (e_local == local.as_bytes() && e_uri.as_deref().unwrap_or(b"") == uri.as_bytes())
                    .then_some(re)
                    .ok_or(EE::NotFound)
            }
            (SK::XML_ELEMENT, EditStep::Key(k)) => {
                let idx = tree
                    .find_child_indexed(cur, IndexKeyKind::ElementName, k.as_bytes(), |t, c| {
                        let nid = c.as_node()?;
                        t.is_kind(nid, SK::XML_ELEMENT)
                            .then(|| element_tag_name(t, nid))
                            .flatten()
                    })
                    .ok_or(EE::NotFound)?;
                tree.child_node(cur, idx).ok_or(EE::InvalidTarget)
            }
            (SK::XML_ELEMENT, EditStep::ExpandedName { uri, local }) => {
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
                Err(EE::NotFound)
            }
            (SK::XML_ELEMENT, EditStep::Attr(name)) => {
                let tag = XmlElement::tag_node(tree, cur).ok_or(EE::InvalidTarget)?;
                XmlAttrList::find_attr(tree, tag, name.as_bytes())
                    .map(|(_, a)| a)
                    .ok_or(EE::NotFound)
            }
            (SK::XML_ELEMENT, EditStep::Index(i)) => {
                let (_, sibs) = same_name_siblings(tree, cur).ok_or(EE::NotFound)?;
                if sibs.len() < 2 || sibs[0].1 != cur {
                    return Err(EE::NotFound);
                }
                sibs.get(i).map(|&(_, nid)| nid).ok_or(EE::NotFound)
            }
            _ => Err(EE::NotFound),
        }
    }

    fn set(&self, tree: &mut CstTree, target: ChildId, value: VS) -> Result<(), EE> {
        if let Some(attr) = target.as_node().filter(|&n| tree.is_kind(n, SK::XML_ATTR)) {
            return set_attr_node_value(tree, attr, &value);
        }
        if let VS::Raw(raw) = value {
            return self.replace_raw(tree, target, &raw);
        }
        let elem = resolve_element_node(tree, target)?;
        if let VS::Array(items) = value {
            return set_element_array(tree, elem, &items);
        }
        if value.is_scalar() {
            let escaped =
                format_xml_scalar_for_text(&value, XmlElement::has_xml_space_preserve(tree, elem))?;
            if matches!(value, VS::Null) {
                return clear_element_body(tree, elem, true);
            }
            expand_if_self_closing(tree, elem, false)?;
            let body_end = tree.children_of(elem).len().saturating_sub(1);
            return BatchEditor::run(tree, |ed| {
                strip_element_interior_tag_ws(ed, elem);
                let repl = if escaped.is_empty() {
                    Vec::new()
                } else {
                    let tok = ed.synth_tok(TK::TEXT, 0, &escaped, &[], &[])?;
                    vec![ed.synth_node(SK::XML_TEXT, 0, 0, &[tok])?]
                };
                ed.splice_children(elem, 1..body_end, repl);
                Ok(())
            });
        }

        let VS::Object(members) = value else {
            return Err(EE::UnspellableValue);
        };
        let (depth, elem_scope, preserve) = (
            element_depth(tree, elem),
            effective_scope_at(tree, elem, true)?,
            XmlElement::has_xml_space_preserve(tree, elem),
        );
        validate_object_members_spec(&members, &elem_scope, depth, preserve)?;
        if members.is_empty() {
            return clear_element_body(tree, elem, false);
        }

        let child_ctx = XmlBuildCtx::for_elem_insert(tree, elem, false);
        expand_if_self_closing(tree, elem, child_ctx.multiline)?;
        let body_end = tree.children_of(elem).len().saturating_sub(1);
        BatchEditor::run(tree, |ed| {
            ensure_open_tag_newline(ed, elem, child_ctx.multiline, child_ctx.nl)?;
            if child_ctx.multiline
                && let Some(ct) = element_close_tag(ed.tree(), elem)
                && let Some(clt) = ed.tree().first_token(ct)
            {
                let (own_ind, mut cl) = (leading_indent_bytes(ed.tree(), elem), Vec::new());
                push_indent_trivia(ed, &own_ind, &mut cl)?;
                ed.set_lead(ct, clt, cl);
            }
            let mut built = Vec::new();
            for (k, v) in &members {
                build_xml_member_elements(ed, k, v, &child_ctx, &elem_scope, depth, &mut built)?;
            }
            ed.splice_children(elem, 1..body_end, built);
            Ok(())
        })
    }

    fn replace_raw(&self, tree: &mut CstTree, target: ChildId, raw: &str) -> Result<(), EE> {
        let elem = resolve_element_node(tree, target)?;
        let (parent, slot) = node_parent_and_slot(tree, elem)?;
        let anc_scope = effective_scope_at(tree, elem, false)?;
        let parent_preserve = !parent.is_none() && XmlElement::has_xml_space_preserve(tree, parent);
        let (parsed, elem_in_parsed) = parse_raw_xml_element(raw, &anc_scope, parent_preserve)?;
        if element_depth(tree, elem) + subtree_height(&parsed, elem_in_parsed) - 1 > MAX_XML_DEPTH {
            return Err(EE::Limit(CstLimitError::NodeLimitExceeded));
        }
        let (target_indent, (lead, trail)) = (
            leading_indent_bytes(tree, elem),
            node_outer_trivia(tree, elem),
        );
        BatchEditor::run(tree, |ed| {
            let new_elem = clone_parsed_xml_element(
                ed,
                &parsed,
                elem_in_parsed,
                &target_indent,
                &lead,
                &trail,
            )?;
            ed.replace_subtree(parent, slot, ChildId::node(new_elem)?);
            Ok(())
        })
    }

    fn insert(
        &self,
        tree: &mut CstTree,
        container: ChildId,
        pos: Position,
        spec: InsertSpec,
    ) -> Result<NodeId, EE> {
        if container.as_node() == Some(tree.root()) && tree.is_kind(tree.root(), SK::XML_DOCUMENT) {
            return Err(EE::RootShape);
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
    ) -> Result<DeleteOutcome, EE> {
        if let Some(attr) = target.as_node().filter(|&n| tree.is_kind(n, SK::XML_ATTR)) {
            delete_attr_node(tree, attr)?;
            return Ok(DeleteOutcome::default());
        }
        let (parent, child_idx, elem) = resolve_xml_entry_in_container(tree, target)?;
        let deleted_first_token = tree.first_token(elem);
        let hoisted = compute_hoisted_comment(tree, parent, child_idx, elem, policy);
        BatchEditor::run(tree, |ed| {
            apply_hoisted_comment(ed, hoisted.as_ref());
            ed.remove_child(parent, child_idx);
            Ok(())
        })?;
        Ok(DeleteOutcome {
            deleted_first_token,
            hoisted,
        })
    }

    fn rename(&self, tree: &mut CstTree, target: ChildId, new_key: &str) -> Result<(), EE> {
        if !is_valid_qname(new_key) {
            return Err(EE::BadName);
        }
        if let Some(attr) = target.as_node().filter(|&n| tree.is_kind(n, SK::XML_ATTR)) {
            return rename_attr_node(tree, attr, new_key);
        }
        let elem = resolve_element_node(tree, target)?;
        validate_qname_in_scope(new_key, &effective_scope_at(tree, elem, true)?)?;
        let open_tag = XmlElement::tag_node(tree, elem).ok_or(EE::InvalidTarget)?;
        let open_name = element_open_name_token(tree, elem).ok_or(EE::InvalidTarget)?;
        let close_pair = element_close_tag(tree, elem).zip(element_close_name_token(tree, elem));
        BatchEditor::run(tree, |ed| {
            ed.replace_token_bytes_in(open_tag, open_name, new_key.as_bytes().to_vec());
            if let Some((ct, nt)) = close_pair {
                ed.replace_token_bytes_in(ct, nt, new_key.as_bytes().to_vec());
            }
            Ok(())
        })
    }

    fn reorder(
        &self,
        tree: &mut CstTree,
        container: ChildId,
        new_order: &[usize],
    ) -> Result<(), EE> {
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
            return Err(EE::InvalidTarget);
        };
        if slots.is_empty() {
            return Ok(());
        }
        validate_permutation(slots.len(), new_order)?;
        let slot_idxs: Vec<usize> = slots.iter().map(|&(i, _)| i).collect();
        let reordered: Vec<NodeId> = new_order.iter().map(|&o| slots[o].1).collect();
        BatchEditor::run(tree, |ed| {
            splice_reordered_slots(ed, parent, &slot_idxs, &reordered)
        })
    }

    fn move_node(
        &self,
        tree: &mut CstTree,
        src: ChildId,
        dst_container: ChildId,
        pos: Position,
        policy: CommentPolicy,
    ) -> Result<DeleteOutcome, EE> {
        move_xml_element(tree, src, dst_container, pos, policy)
    }

    fn set_fact(&self, tree: &mut CstTree, target: ChildId, fact: FE) -> Result<(), EE> {
        match fact {
            FE::HeadComment(ref s) | FE::InlineComment(ref s) | FE::FooterComment(ref s) => {
                validate_xml_comment(s)?;
                let sel = match fact {
                    FE::HeadComment(_) => FS::HeadComment,
                    FE::InlineComment(_) => FS::InlineComment,
                    _ => FS::FooterComment,
                };
                mutate_xml_comment(tree, target, sel, Some(s))
            }
            FE::XmlAttr { name, value } => set_xml_attr_fact(tree, target, &name, &value),
            FE::XmlNs { prefix, uri } => mutate_xml_ns_fact(tree, target, &prefix, Some(&uri)),
            FE::XmlPi { target: t, data } => set_xml_pi_fact(tree, target, &t, &data),
            FE::YamlTag(_) | FE::YamlAnchor(_) => Err(EE::UnspellableValue),
        }
    }

    fn delete_fact(&self, tree: &mut CstTree, target: ChildId, selector: FS) -> Result<(), EE> {
        match selector {
            FS::HeadComment | FS::InlineComment | FS::FooterComment => {
                mutate_xml_comment(tree, target, selector, None)
            }
            FS::XmlAttr(name) => delete_xml_attr_fact(tree, target, &name),
            FS::XmlNs(prefix) => mutate_xml_ns_fact(tree, target, &prefix, None),
            FS::XmlPi(pi_target) => delete_xml_pi_fact(tree, target, &pi_target),
            FS::YamlTag | FS::YamlAnchor => Err(EE::UnspellableValue),
        }
    }

    fn flow_to_block(
        &self,
        tree: &mut CstTree,
        target: ChildId,
        indent: usize,
        tab: bool,
    ) -> Result<(), EE> {
        let elem = resolve_element_node(tree, target)?;
        let (step, base, nl) = (
            make_indent_step(indent, tab),
            leading_indent_bytes(tree, elem),
            detect_newline_with_ancestors(tree, elem),
        );
        reflow_element_block(tree, elem, &base, &step, nl)
    }

    fn block_to_flow(&self, tree: &mut CstTree, target: ChildId) -> Result<(), EE> {
        compact_element_flow(tree, resolve_element_node(tree, target)?)
    }

    fn reflow_root(&self, tree: &mut CstTree, indent: usize, tab: bool) -> Result<(), EE> {
        match root_element(tree) {
            Some(re) => self.flow_to_block(tree, ChildId::node(re)?, indent, tab),
            None => Ok(()),
        }
    }
}

fn clear_element_body(tree: &mut CstTree, elem: NodeId, strip_ws: bool) -> Result<(), EE> {
    if !XmlElement::is_self_closing(tree, elem) {
        let body_end = tree.children_of(elem).len().saturating_sub(1);
        BatchEditor::run(tree, |ed| {
            if body_end > 1 {
                ed.splice_children(elem, 1..body_end, Vec::new());
            }
            if strip_ws {
                strip_element_interior_tag_ws(ed, elem);
            }
            Ok(())
        })?;
    }
    Ok(())
}

fn validate_value_spec(
    value: &VS,
    scope: &EffectiveNsScope,
    parent_depth: usize,
    preserve: bool,
) -> Result<(), EE> {
    match value {
        VS::Null | VS::Bool(_) | VS::Int(_) => Ok(()),
        VS::Float(f) if f.is_finite() => Ok(()),
        VS::String(s) if s.chars().all(is_xml_char) => Ok(()),
        VS::Raw(raw) => parse_raw_xml_body(raw, scope, parent_depth, preserve).map(|_| ()),
        VS::Object(sub) => validate_object_members_spec(sub, scope, parent_depth + 1, preserve),
        _ => Err(EE::UnspellableValue),
    }
}

fn validate_qname_in_scope(qname: &str, scope: &EffectiveNsScope) -> Result<(), EE> {
    if !is_valid_qname(qname) {
        return Err(EE::BadName);
    }
    let (pfx, _) = NamespaceTable::split_qname(qname.as_bytes());
    if !pfx.is_empty() && (pfx == b"xmlns" || scope.resolve_prefix(pfx).is_none()) {
        return Err(EE::BadName);
    }
    Ok(())
}

fn validate_member_value(
    value: &VS,
    scope: &EffectiveNsScope,
    depth: usize,
    preserve: bool,
) -> Result<(), EE> {
    match value {
        VS::Array(items) if items.is_empty() => Err(EE::EmptyMarkupArray),
        VS::Array(items) => items
            .iter()
            .try_for_each(|it| validate_value_spec(it, scope, depth, preserve)),
        other => validate_value_spec(other, scope, depth, preserve),
    }
}

fn validate_object_members_spec(
    members: &[(String, VS)],
    scope: &EffectiveNsScope,
    depth: usize,
    preserve: bool,
) -> Result<(), EE> {
    if members.is_empty() {
        return Ok(());
    }
    if depth >= MAX_XML_DEPTH {
        return Err(EE::Limit(CstLimitError::NodeLimitExceeded));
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
) -> Result<(NodeId, usize, NodeId), EE> {
    if let Some(nid) = cid.as_node().filter(|&n| tree.is_kind(n, SK::XML_ATTR)) {
        let (tag, idx) = node_parent_and_slot(tree, nid)?;
        return Ok((tag, idx, nid));
    }
    let elem = resolve_element_node(tree, cid)?;
    let (parent, idx) = node_parent_and_slot(tree, elem)?;
    tree.is_kind(parent, SK::XML_ELEMENT)
        .then_some((parent, idx, elem))
        .ok_or(EE::InvalidTarget)
}

fn resolve_xml_insert_index(tree: &CstTree, container: NodeId, pos: Position) -> Result<usize, EE> {
    if !tree.is_kind(container, SK::XML_ELEMENT) {
        return Err(EE::InvalidTarget);
    }
    if XmlElement::is_self_closing(tree, container) {
        return match pos {
            Position::First | Position::Last | Position::At(0) => Ok(1),
            Position::At(_) => Err(EE::NotFound),
            Position::Before(_) | Position::After(_) => Err(EE::InvalidTarget),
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
            .ok_or(EE::InvalidTarget)
    })
}

fn set_element_array(tree: &mut CstTree, elem: NodeId, items: &[VS]) -> Result<(), EE> {
    if items.is_empty() {
        return Err(EE::EmptyMarkupArray);
    }
    if items.iter().any(|v| matches!(v, VS::Array(_))) {
        return Err(EE::UnspellableValue);
    }
    let (parent, sibs) = same_name_siblings(tree, elem).ok_or(EE::RootShape)?;
    let tag_owned = String::from(
        core::str::from_utf8(element_tag_name(tree, elem).ok_or(EE::InvalidTarget)?)
            .map_err(|_| EE::InvalidTarget)?,
    );
    let (depth, parent_scope, ctx) = (
        element_depth(tree, elem),
        effective_scope_at(tree, parent, true)?,
        XmlBuildCtx::for_children_of(tree, parent),
    );
    for item in items {
        validate_value_spec(item, &parent_scope, depth - 1, ctx.preserve_space)?;
    }
    let ((first_lead, last_trail), replace_group) = (
        node_outer_trivia(tree, elem),
        sibs.len() >= 2 && sibs[0].1 == elem,
    );
    let first_slot = sibs
        .iter()
        .find(|&&(_, n)| n == elem)
        .map(|&(i, _)| i)
        .ok_or(EE::NotFound)?;

    BatchEditor::run(tree, |ed| {
        let mut built = Vec::with_capacity(items.len());
        for (i, item) in items.iter().enumerate() {
            let lead = if i == 0 {
                first_lead.clone()
            } else if ctx.multiline {
                let mut v = Vec::new();
                push_indent_trivia(ed, &ctx.indent, &mut v)?;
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
                ed,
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
        Ok(())
    })
}

fn insert_repeated_item(
    tree: &mut CstTree,
    target_elem: NodeId,
    pos: Position,
    value: VS,
) -> Result<NodeId, EE> {
    if matches!(value, VS::Array(_)) {
        return Err(EE::UnspellableValue);
    }
    let (parent, sibs) = same_name_siblings(tree, target_elem).ok_or(EE::RootShape)?;
    let (first_slot, last_slot) = (
        sibs.first().ok_or(EE::NotFound)?.0,
        sibs.last().ok_or(EE::NotFound)?.0,
    );
    let tag_name = String::from(
        core::str::from_utf8(element_tag_name(tree, target_elem).ok_or(EE::InvalidTarget)?)
            .map_err(|_| EE::InvalidTarget)?,
    );
    let (depth, parent_scope, ctx) = (
        element_depth(tree, target_elem),
        effective_scope_at(tree, parent, true)?,
        XmlBuildCtx::for_children_of(tree, parent),
    );
    validate_value_spec(&value, &parent_scope, depth - 1, ctx.preserve_space)?;
    let sib_slots: Vec<usize> = sibs.iter().map(|&(i, _)| i).collect();
    let insert_idx =
        resolve_position_in_slots(tree, &sib_slots, first_slot, last_slot + 1, pos, |t, a| {
            let an = resolve_element_node(t, a)?;
            sibs.iter()
                .find(|&&(_, n)| n == an)
                .map(|&(i, _)| i)
                .ok_or(EE::InvalidTarget)
        })?;
    BatchEditor::run(tree, |ed| {
        let (lead, trail) = child_outer_trivia(ed, &ctx)?;
        let new_elem = build_xml_element(
            ed,
            &tag_name,
            &value,
            &ctx,
            &parent_scope,
            &lead,
            &trail,
            depth - 1,
        )?;
        ed.insert_child(parent, insert_idx, ChildId::node(new_elem)?);
        Ok(new_elem)
    })
}

fn prepare_elem_insert(
    tree: &mut CstTree,
    parent: NodeId,
    pos: Position,
) -> Result<(usize, usize, EffectiveNsScope, XmlBuildCtx), EE> {
    let depth = element_depth(tree, parent);
    if depth >= MAX_XML_DEPTH {
        return Err(EE::Limit(CstLimitError::NodeLimitExceeded));
    }
    Ok((
        depth,
        resolve_xml_insert_index(tree, parent, pos)?,
        effective_scope_at(tree, parent, true)?,
        XmlBuildCtx::for_elem_insert(tree, parent, has_text_or_cdata(tree, parent)),
    ))
}

fn finish_elem_insert(
    ed: &mut BatchEditor<'_>,
    parent: NodeId,
    insert_idx: usize,
    ctx: &XmlBuildCtx,
    cids: Vec<ChildId>,
) -> Result<(), EE> {
    ensure_open_tag_newline(ed, parent, ctx.multiline, ctx.nl)?;
    ensure_prev_child_newline(ed, parent, insert_idx, ctx.multiline, ctx.nl)?;
    ed.splice_children(parent, insert_idx..insert_idx, cids);
    Ok(())
}

fn insert_member_into_elem(
    tree: &mut CstTree,
    parent: NodeId,
    pos: Position,
    key: &str,
    value: VS,
) -> Result<NodeId, EE> {
    let (depth, insert_idx, scope, ctx) = prepare_elem_insert(tree, parent, pos)?;
    validate_qname_in_scope(key, &scope)?;
    validate_member_value(&value, &scope, depth, ctx.preserve_space)?;
    expand_if_self_closing(tree, parent, ctx.multiline)?;
    BatchEditor::run(tree, |ed| {
        let mut built = Vec::new();
        let first = build_xml_member_elements(ed, key, &value, &ctx, &scope, depth, &mut built)?;
        finish_elem_insert(ed, parent, insert_idx, &ctx, built)?;
        Ok(first)
    })
}

fn insert_raw_into_elem(
    tree: &mut CstTree,
    parent: NodeId,
    pos: Position,
    raw: &str,
) -> Result<NodeId, EE> {
    let (depth, insert_idx, scope, ctx) = prepare_elem_insert(tree, parent, pos)?;
    let (parsed, elem_in_parsed) = parse_raw_xml_element(raw, &scope, ctx.preserve_space)?;
    if depth + subtree_height(&parsed, elem_in_parsed) > MAX_XML_DEPTH {
        return Err(EE::Limit(CstLimitError::NodeLimitExceeded));
    }
    expand_if_self_closing(tree, parent, ctx.multiline)?;
    BatchEditor::run(tree, |ed| {
        let (lead, trail) = child_outer_trivia(ed, &ctx)?;
        let new_elem =
            clone_parsed_xml_element(ed, &parsed, elem_in_parsed, &ctx.indent, &lead, &trail)?;
        finish_elem_insert(ed, parent, insert_idx, &ctx, vec![ChildId::node(new_elem)?])?;
        Ok(new_elem)
    })
}

/// Moves `src` element into `dst_container` at `pos` with Δ-indent shifting, `xml:space`
/// boundary preservation, and the mandatory W3C Namespaces in XML 1.0 fixup pass.
fn move_xml_element(
    tree: &mut CstTree,
    src_cid: ChildId,
    dst_cid: ChildId,
    pos: Position,
    policy: CommentPolicy,
) -> Result<DeleteOutcome, EE> {
    let (src_parent, src_idx, src_elem) = resolve_xml_entry_in_container(tree, src_cid)?;
    let dst_elem = resolve_element_node(tree, dst_cid)?;
    if tree.is_ancestor_of(src_elem, dst_elem) {
        return Err(EE::InvalidTarget);
    }
    let dst_depth = element_depth(tree, dst_elem);
    if dst_depth + subtree_height(tree, src_elem) > MAX_XML_DEPTH {
        return Err(EE::Limit(CstLimitError::NodeLimitExceeded));
    }
    let insert_idx = resolve_xml_insert_index(tree, dst_elem, pos)?;
    if src_parent == dst_elem && (insert_idx == src_idx || insert_idx == src_idx + 1) {
        return Ok(DeleteOutcome::default());
    }

    let ns_needs = snapshot_subtree_ns_needs(tree, src_elem)?;
    let dst_scope = effective_scope_at(tree, dst_elem, true)?;
    let mut fixups = compute_ns_fixup_decls(&ns_needs, &dst_scope);
    let (src_preserve, dst_preserve) = (
        XmlElement::has_xml_space_preserve(tree, src_elem),
        XmlElement::has_xml_space_preserve(tree, dst_elem),
    );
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

    let tag_name = element_tag_name(tree, src_elem).ok_or(EE::InvalidTarget)?;
    let mut merged_attrs = extract_element_attrs(tree, src_elem)?;
    for (fx_name, fx_val) in &fixups {
        if let Some(slot) = merged_attrs.iter_mut().find(|(n, _)| n == fx_name) {
            slot.1 = fx_val.clone();
        } else {
            merged_attrs.push((fx_name.clone(), fx_val.clone()));
        }
    }
    validate_tag_with_attrs(&dst_scope, tag_name, &merged_attrs)?;

    let (deleted_first_token, hoisted) = (
        tree.first_token(src_elem),
        compute_hoisted_comment(tree, src_parent, src_idx, src_elem, policy),
    );
    let src_indent = leading_indent_bytes(tree, src_elem);
    let dst_ml = !dst_preserve
        && !has_text_or_cdata(tree, dst_elem)
        && (is_multiline_interior(tree, dst_elem)
            || XmlElement::is_self_closing(tree, dst_elem)
            || is_multiline_interior(tree, tree.root()));
    let (dst_nl, dst_indent) = (
        detect_newline_with_ancestors(tree, dst_elem),
        if dst_ml {
            detect_child_indent(tree, dst_elem)
        } else {
            Vec::new()
        },
    );
    let delta = dst_indent.len() as isize - src_indent.len() as isize;
    let (src_lead, src_trail) = node_outer_trivia(tree, src_elem);
    let split = classify_item_leading(&src_lead);
    let attached = if policy == CommentPolicy::PreserveDetached && split.has_detached_comment {
        &src_lead[split.detached_end..]
    } else {
        &src_lead[..]
    };
    let attached_prefix = attached[..strip_trailing_hws_len(attached)].to_vec();

    expand_if_self_closing(tree, dst_elem, dst_ml)?;
    let moved_elem = BatchEditor::run(tree, |ed| {
        let mut new_lead = if dst_preserve {
            let cs: Vec<_> = attached_prefix
                .iter()
                .copied()
                .filter(|p| p.kind().is_comment())
                .collect();
            clone_trivia_self(ed, &cs)?
        } else {
            clone_trivia_self(ed, &attached_prefix)?
        };
        if dst_ml {
            push_indent_trivia(ed, &dst_indent, &mut new_lead)?;
        }
        let (mut new_trail, mut has_nl_tr) = (Vec::new(), false);
        for &p in &src_trail {
            if dst_preserve {
                if p.kind().is_comment() {
                    let b = ed.tree().trivia_bytes(p).to_vec();
                    new_trail.push(ed.make_synth_trivia(p.kind(), &b)?);
                }
            } else if p.kind() == TrK::Newline {
                has_nl_tr = true;
                new_trail.push(ed.nl(dst_nl)?);
            } else {
                let b = ed.tree().trivia_bytes(p).to_vec();
                new_trail.push(ed.make_synth_trivia(p.kind(), &b)?);
            }
        }
        if dst_ml && !has_nl_tr {
            new_trail.push(ed.nl(dst_nl)?);
        }

        let moved = clone_subtree(ed, None, src_elem, None, &new_lead, &new_trail)?;
        if delta != 0 {
            shift_xml_subtree_indent(ed, moved, delta, true)?;
        }
        if !fixups.is_empty()
            && let Some(moved_tag) = XmlElement::tag_node(ed.tree(), moved)
        {
            let mut specs = Vec::with_capacity(fixups.len());
            for (n, v) in &fixups {
                specs.push((
                    n.as_slice(),
                    core::str::from_utf8(v).map_err(|_| EE::SyntaxError)?,
                ));
            }
            set_or_insert_attrs_on_tag(ed, moved_tag, &specs)?;
        }
        apply_hoisted_comment(ed, hoisted.as_ref());
        ensure_open_tag_newline(ed, dst_elem, dst_ml, dst_nl)?;
        ensure_prev_child_newline(ed, dst_elem, insert_idx, dst_ml, dst_nl)?;
        let moved_cid = ChildId::node(moved)?;
        if src_parent == dst_elem && insert_idx < src_idx {
            ed.remove_child(src_parent, src_idx);
            ed.insert_child(dst_elem, insert_idx, moved_cid);
        } else {
            ed.insert_child(dst_elem, insert_idx, moved_cid);
            ed.remove_child(src_parent, src_idx);
        }
        Ok(moved)
    })?;

    let final_dst_scope = effective_scope_at(tree, dst_elem, true)?;
    validate_subtree_namespaces(tree, moved_elem, &final_dst_scope, dst_depth + 1)?;
    Ok(DeleteOutcome {
        deleted_first_token,
        hoisted,
    })
}
