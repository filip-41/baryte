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
    MAX_XML_DEPTH, XmlCstAdapter, element_attrs, element_close_name_token, element_close_tag,
    element_depth, element_open_name_token, element_tag_name, escape_xml_attr, escape_xml_text,
    is_valid_qname, is_xml_char, resolve_element_node, root_element, same_name_siblings,
    subtree_height, validate_xml_comment,
};
use crate::model::TreeTape;
use crate::model::cst::driver::{
    CstEditDriver, DeleteOutcome, EditStep, FactEdit as FE, FactSelector as FS, InsertSpec,
    PatchPlan, PatchReq, PatchStep, Position, ValueSpec as VS, parse_canonical_index, patch_caps,
};
use crate::model::cst::editor::{BatchEditor, TapeProvenance};
use crate::model::cst::helpers::{
    apply_hoisted_comment, clone_subtree, clone_trivia_self, compute_hoisted_comment,
    detect_newline_with_ancestors, make_indent_step, node_outer_trivia, node_parent_and_slot,
    push_indent_trivia, resolve_position_in_slots, splice_reordered_slots, strip_trailing_hws_len,
    validate_permutation,
};
use crate::model::cst::layout::{EditError as EE, QuoteStyle};
use crate::model::cst::source::SourceBuf;
use crate::model::cst::tree::{ChildId, CstTree, IndexKeyKind, NodeId, TriviaKind as TrK};
use crate::model::cst::trivia::{CommentPolicy, classify_item_leading, leading_indent_bytes};
use crate::model::cst::{CstLimitError, SyntaxKind as SK, TokenKind as TK};
use crate::model::facts::{NamespaceTable, TreeFacts};

macro_rules! xml_driver_delegates {
    ($(fn $name:ident $(<$lt:lifetime>)? (&$s:ident $(, $a:ident : $t:ty)*) -> $r:ty = $b:expr;)*) => {$(
        fn $name $(<$lt>)? (&$s $(, $a: $t)*) -> $r { $b }
    )*};
}

impl CstEditDriver for XmlCstAdapter {
    xml_driver_delegates!(
        fn parse(&self, src: SourceBuf) -> Result<CstTree, EE> = parse_xml_cst(src);
        fn validate_bytes(&self, bytes: &[u8]) -> Result<(), EE> = {
            let tree = parse_xml_cst(SourceBuf::from_utf8(bytes.to_vec()).map_err(|_| EE::InvalidResult)?).map_err(|_| EE::InvalidResult)?;
            project_xml_tape(&tree).map(|_| ()).map_err(|_| EE::InvalidResult)
        };
        fn project_tape<'t>(&self, tree: &'t CstTree) -> Result<(TreeTape<'t>, Option<TreeFacts>, Vec<TapeProvenance>), EE> = project_xml_tape(tree);
        fn root_value_node(&self, tree: &CstTree) -> Option<NodeId> = { let root = tree.root(); tree.is_kind(root, SK::XML_DOCUMENT).then_some(root) };
        fn move_node(&self, tree: &mut CstTree, src: ChildId, dst_container: ChildId, pos: Position, policy: CommentPolicy) -> Result<DeleteOutcome, EE> = move_xml_element(tree, src, dst_container, pos, policy);
        fn block_to_flow(&self, tree: &mut CstTree, target: ChildId) -> Result<(), EE> = compact_element_flow(tree, resolve_element_node(tree, target)?);
        fn reflow_root(&self, tree: &mut CstTree, indent: usize, tab: bool) -> Result<(), EE> = match root_element(tree) { Some(re) => self.flow_to_block(tree, ChildId::node(re)?, indent, tab), None => Ok(()) };
        fn patch_caps(&self) -> u8 = patch_caps::SPECIAL_SEG | patch_caps::MULTI_STEP;
        fn is_virtual_leaf_seg(&self, seg: &str) -> bool = seg == "#text";
        fn is_mutable_map_container(&self, tree: &CstTree, nid: NodeId) -> bool = tree.is_kind(nid, SK::XML_ELEMENT);
        fn is_array_container(&self, tree: &CstTree, nid: NodeId, _last: Option<EditStep<'_>>, add_key: Option<&str>) -> bool = tree.is_kind(nid, SK::XML_ELEMENT) && add_key.is_some_and(|k| k == "-" || parse_canonical_index(k).is_some());
        fn patch_step_override<'s>(&self, tree: &CstTree, cur: NodeId, seg: &'s str) -> Option<PatchStep<'s>> = xml_patch_step(tree, cur, seg);
        fn plan_patch(&self, tree: &CstTree, nid: NodeId, req: PatchReq<'_>) -> Result<PatchPlan, EE> = xml_plan_patch(tree, nid, req);
        fn extract_subtree_doc(&self, tree: &CstTree, nid: NodeId, last_step: Option<EditStep<'_>>) -> Option<(Vec<u8>, bool)> = xml_extract_subtree_doc(tree, nid, last_step);
    );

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
        if xml_spec_has_special_keys(&value) {
            let raw = render_xml_spec_string(elem_tag_str(tree, elem)?, &value)?;
            return self.replace_raw(tree, target, &raw);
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

#[allow(clippy::type_complexity)]
fn prepare_repeated_ctx(
    tree: &CstTree,
    elem: NodeId,
) -> Result<
    (
        NodeId,
        Vec<(usize, NodeId)>,
        String,
        usize,
        EffectiveNsScope,
        XmlBuildCtx,
    ),
    EE,
> {
    let (parent, sibs) = same_name_siblings(tree, elem).ok_or(EE::RootShape)?;
    let tag_name = String::from(
        core::str::from_utf8(element_tag_name(tree, elem).ok_or(EE::InvalidTarget)?)
            .map_err(|_| EE::InvalidTarget)?,
    );
    let (depth, scope, ctx) = (
        element_depth(tree, elem),
        effective_scope_at(tree, parent, true)?,
        XmlBuildCtx::for_children_of(tree, parent),
    );
    Ok((parent, sibs, tag_name, depth, scope, ctx))
}

fn parse_special_xml_item(
    tag: &str,
    item: &VS,
    scope: &EffectiveNsScope,
    depth: usize,
    preserve: bool,
) -> Result<Option<(CstTree, NodeId)>, EE> {
    if !xml_spec_has_special_keys(item) {
        validate_value_spec(item, scope, depth, preserve)?;
        return Ok(None);
    }
    let raw = render_xml_spec_string(tag, item)?;
    let parsed = parse_raw_xml_element(&raw, scope, preserve)?;
    if depth + subtree_height(&parsed.0, parsed.1) > MAX_XML_DEPTH {
        return Err(EE::Limit(CstLimitError::NodeLimitExceeded));
    }
    Ok(Some(parsed))
}

fn set_element_array(tree: &mut CstTree, elem: NodeId, items: &[VS]) -> Result<(), EE> {
    if items.is_empty() {
        return Err(EE::EmptyMarkupArray);
    }
    if items.iter().any(|v| matches!(v, VS::Array(_))) {
        return Err(EE::UnspellableValue);
    }
    let (parent, sibs, tag_owned, depth, parent_scope, ctx) = prepare_repeated_ctx(tree, elem)?;
    let raw_items: Vec<_> = items
        .iter()
        .map(|it| {
            parse_special_xml_item(&tag_owned, it, &parent_scope, depth - 1, ctx.preserve_space)
        })
        .collect::<Result<_, _>>()?;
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
        for (i, (item, parsed)) in items.iter().zip(raw_items.iter()).enumerate() {
            let (mut def_lead, mut def_trail) = child_outer_trivia(ed, &ctx)?;
            if i == 0 {
                def_lead = first_lead.clone();
            }
            if i + 1 == items.len() {
                def_trail = last_trail.clone();
            }
            let n = if let Some((ptree, pelem)) = parsed {
                clone_parsed_xml_element(ed, ptree, *pelem, &ctx.indent, &def_lead, &def_trail)?
            } else {
                build_xml_element(
                    ed,
                    &tag_owned,
                    item,
                    &ctx,
                    &parent_scope,
                    &def_lead,
                    &def_trail,
                    depth - 1,
                )?
            };
            built.push(ChildId::node(n)?);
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
    let (parent, sibs, tag_name, depth, parent_scope, ctx) =
        prepare_repeated_ctx(tree, target_elem)?;
    let (first_slot, last_slot) = (
        sibs.first().ok_or(EE::NotFound)?.0,
        sibs.last().ok_or(EE::NotFound)?.0,
    );
    let parsed_raw = parse_special_xml_item(
        &tag_name,
        &value,
        &parent_scope,
        depth - 1,
        ctx.preserve_space,
    )?;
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
        let new_elem = if let Some((ref ptree, pelem)) = parsed_raw {
            clone_parsed_xml_element(ed, ptree, pelem, &ctx.indent, &lead, &trail)?
        } else {
            build_xml_element(
                ed,
                &tag_name,
                &value,
                &ctx,
                &parent_scope,
                &lead,
                &trail,
                depth - 1,
            )?
        };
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
    if xml_spec_has_special_keys(&value) {
        let mut first = NodeId::NONE;
        for it in xml_spec_items(&value)? {
            let raw = render_xml_spec_string(key, it)?;
            let nid = insert_raw_into_elem(tree, parent, pos, &raw)?;
            if first.is_none() {
                first = nid;
            }
        }
        return Ok(first);
    }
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
    let dst_ctx = XmlBuildCtx::for_elem_insert(tree, dst_elem, has_text_or_cdata(tree, dst_elem));
    let delta = dst_ctx.indent.len() as isize - leading_indent_bytes(tree, src_elem).len() as isize;
    let (src_lead, src_trail) = node_outer_trivia(tree, src_elem);
    let split = classify_item_leading(&src_lead);
    let attached = if policy == CommentPolicy::PreserveDetached && split.has_detached_comment {
        &src_lead[split.detached_end..]
    } else {
        &src_lead[..]
    };
    let attached_prefix = attached[..strip_trailing_hws_len(attached)].to_vec();

    expand_if_self_closing(tree, dst_elem, dst_ctx.multiline)?;
    let moved_elem = BatchEditor::run(tree, |ed| {
        let kept_lead: Vec<_> = attached_prefix
            .iter()
            .copied()
            .filter(|p| !dst_preserve || p.kind().is_comment())
            .collect();
        let mut new_lead = clone_trivia_self(ed, &kept_lead)?;
        if dst_ctx.multiline {
            push_indent_trivia(ed, &dst_ctx.indent, &mut new_lead)?;
        }
        let (mut new_trail, mut has_nl_tr) = (Vec::new(), false);
        for &p in &src_trail {
            if dst_preserve && !p.kind().is_comment() {
                continue;
            }
            if !dst_preserve && p.kind() == TrK::Newline {
                has_nl_tr = true;
                new_trail.push(ed.nl(dst_ctx.nl)?);
            } else {
                let b = ed.tree().trivia_bytes(p).to_vec();
                new_trail.push(ed.make_synth_trivia(p.kind(), &b)?);
            }
        }
        if dst_ctx.multiline && !has_nl_tr {
            new_trail.push(ed.nl(dst_ctx.nl)?);
        }

        let moved = clone_subtree(ed, None, src_elem, None, &new_lead, &new_trail)?;
        if delta != 0 {
            shift_xml_subtree_indent(ed, moved, delta, true)?;
        }
        if !fixups.is_empty()
            && let Some(moved_tag) = XmlElement::tag_node(ed.tree(), moved)
        {
            let specs: Vec<_> = fixups
                .iter()
                .map(|(n, v)| {
                    Ok((
                        n.as_slice(),
                        core::str::from_utf8(v).map_err(|_| EE::SyntaxError)?,
                    ))
                })
                .collect::<Result<_, EE>>()?;
            set_or_insert_attrs_on_tag(ed, moved_tag, &specs)?;
        }
        apply_hoisted_comment(ed, hoisted.as_ref());
        ensure_open_tag_newline(ed, dst_elem, dst_ctx.multiline, dst_ctx.nl)?;
        ensure_prev_child_newline(ed, dst_elem, insert_idx, dst_ctx.multiline, dst_ctx.nl)?;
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

// RFC 6902 / CST patch hooks for XML attributes, `#text`, and repeated siblings

fn xml_patch_step<'s>(t: &CstTree, cur: NodeId, seg: &'s str) -> Option<PatchStep<'s>> {
    t.is_kind(cur, SK::XML_ELEMENT).then(|| {
        seg.strip_prefix('@')
            .map(|a| PatchStep::Exact(EditStep::Attr(a)))
            .or_else(|| parse_canonical_index(seg).map(PatchStep::IndexOrKey))
    })?
}

fn xml_spec_has_special_keys(val: &VS) -> bool {
    match val {
        VS::Object(es) => es
            .iter()
            .any(|(k, v)| k.starts_with('@') || k == "#text" || xml_spec_has_special_keys(v)),
        VS::Array(xs) => xs.iter().any(xml_spec_has_special_keys),
        _ => false,
    }
}

fn xml_spec_scalar_str(val: &VS) -> Result<String, EE> {
    match val {
        VS::String(s) | VS::Raw(s) => Ok(s.clone()),
        VS::Float(f) if *f == 0.0 => Ok(String::from("0")),
        _ => String::from_utf8(super::build::format_xml_scalar_bytes(val)?)
            .map_err(|_| EE::UnspellableValue),
    }
}

fn xml_spec_items(val: &VS) -> Result<&[VS], EE> {
    match val {
        VS::Array(xs) if xs.is_empty() => Err(EE::EmptyMarkupArray),
        VS::Array(xs) => Ok(xs),
        other => Ok(core::slice::from_ref(other)),
    }
}

fn render_xml_spec_raw(tag: &str, val: &VS, depth: usize, out: &mut Vec<u8>) -> Result<(), EE> {
    if depth >= MAX_XML_DEPTH {
        return Err(EE::Limit(CstLimitError::NodeLimitExceeded));
    }
    if !is_valid_qname(tag) {
        return Err(EE::BadName);
    }
    out.push(b'<');
    out.extend_from_slice(tag.as_bytes());
    match val {
        VS::Null => {
            out.extend_from_slice(b"/>");
            return Ok(());
        }
        VS::Array(_) => return Err(EE::UnspellableValue),
        VS::Object(entries) => {
            let (mut text, mut children) = (None, Vec::new());
            for (k, v) in entries {
                if let Some(a) = k.strip_prefix('@') {
                    if !is_valid_qname(a) {
                        return Err(EE::BadName);
                    }
                    out.push(b' ');
                    out.extend_from_slice(a.as_bytes());
                    out.push(b'=');
                    escape_xml_attr(&xml_spec_scalar_str(v)?, QuoteStyle::Double, out)?;
                } else if k == "#text" {
                    text = Some(xml_spec_scalar_str(v)?);
                } else {
                    children.push((k.as_str(), v));
                }
            }
            if text.as_ref().is_none_or(String::is_empty) && children.is_empty() {
                out.extend_from_slice(b"/>");
                return Ok(());
            }
            out.push(b'>');
            if let Some(ref t) = text {
                escape_xml_text(t, out)?;
            }
            for (ck, cv) in children {
                for it in xml_spec_items(cv)? {
                    render_xml_spec_raw(ck, it, depth + 1, out)?;
                }
            }
        }
        _ => {
            out.push(b'>');
            escape_xml_text(&xml_spec_scalar_str(val)?, out)?;
        }
    }
    out.extend_from_slice(b"</");
    out.extend_from_slice(tag.as_bytes());
    out.push(b'>');
    Ok(())
}

fn render_xml_spec_string(tag: &str, val: &VS) -> Result<String, EE> {
    let mut buf = Vec::new();
    render_xml_spec_raw(tag, val, 0, &mut buf)?;
    String::from_utf8(buf).map_err(|_| EE::UnspellableValue)
}

fn elem_tag_str(t: &CstTree, nid: NodeId) -> Result<&str, EE> {
    core::str::from_utf8(element_tag_name(t, nid).ok_or(EE::NotFound)?).map_err(|_| EE::NotFound)
}

fn build_updated_xml_text_raw(
    t: &CstTree,
    parent: NodeId,
    new_text: Option<&str>,
    must_exist: bool,
) -> Result<String, EE> {
    let mut esc_bytes = Vec::new();
    if let Some(txt) = new_text {
        escape_xml_text(txt, &mut esc_bytes)?;
    }
    let esc = core::str::from_utf8(&esc_bytes).map_err(|_| EE::UnspellableValue)?;
    let (ch, mut tmp) = (t.children_of(parent), Vec::new());
    let open = ch.first().and_then(|c| c.as_node()).ok_or(EE::NotFound)?;
    let is_empty = t.is_kind(open, SK::XML_EMPTY_TAG);
    let body = if is_empty {
        &[]
    } else {
        &ch[1..ch.len().saturating_sub(1)]
    };
    let has_child_elem = body
        .iter()
        .filter_map(|c| c.as_node())
        .any(|n| t.is_kind(n, SK::XML_ELEMENT));
    if element_attrs(t, parent).is_empty() && !has_child_elem {
        return Err(if new_text.is_some() && !must_exist {
            EE::InvalidTarget
        } else {
            EE::NotFound
        });
    }
    let render_trim = |nid: NodeId, lead: bool, trail: bool, buf: &mut Vec<u8>| -> String {
        buf.clear();
        t.render_subtree_into(nid, buf);
        let tlen = |ps: &[crate::model::cst::TriviaPiece]| -> usize {
            ps.iter().map(|p| p.as_span_ref().len() as usize).sum()
        };
        let l = lead
            .then(|| t.first_token(nid).map(|tk| tlen(t.leading_trivia(tk))))
            .flatten()
            .unwrap_or(0)
            .min(buf.len());
        let r = trail
            .then(|| t.last_token(nid).map(|tk| tlen(t.trailing_trivia(tk))))
            .flatten()
            .unwrap_or(0)
            .min(buf.len() - l);
        String::from(core::str::from_utf8(&buf[l..buf.len() - r]).unwrap_or_default())
    };
    if is_empty {
        if must_exist || new_text.is_none() {
            return Err(EE::NotFound);
        }
        let head = render_trim(open, true, true, &mut tmp);
        return Ok(alloc::format!(
            "{}>{esc}</{}>",
            head.trim_end_matches("/>"),
            elem_tag_str(t, parent)?
        ));
    }
    let close = ch.last().and_then(|c| c.as_node()).ok_or(EE::NotFound)?;
    let mut raw = render_trim(open, true, false, &mut tmp);
    let (after_open, mut found_text, mut placed) = (raw.len(), false, false);
    for nid in body.iter().filter_map(|c| c.as_node()) {
        let (s, k) = (render_trim(nid, false, false, &mut tmp), t.kind_of(nid));
        if !matches!(k, Some(SK::XML_TEXT | SK::XML_CDATA))
            || (k == Some(SK::XML_TEXT)
                && s.bytes().all(|b| matches!(b, b' ' | b'\t' | b'\r' | b'\n')))
        {
            raw.push_str(&s);
            continue;
        }
        found_text = true;
        for p in t
            .children_of(nid)
            .iter()
            .filter_map(|c| c.as_token())
            .flat_map(|tk| t.leading_trivia(tk).iter().chain(t.trailing_trivia(tk)))
        {
            if matches!(p.kind(), TrK::LineComment | TrK::BlockComment)
                && let Ok(cs) = core::str::from_utf8(t.span_bytes(p.as_span_ref()))
            {
                raw.push_str(cs);
            }
        }
        if !placed && new_text.is_some() {
            raw.push_str(esc);
            placed = true;
        }
    }
    if (must_exist || new_text.is_none()) && !found_text {
        return Err(EE::NotFound);
    }
    if !placed && !esc.is_empty() {
        raw.insert_str(after_open, esc);
    }
    raw.push_str(&render_trim(close, false, true, &mut tmp));
    Ok(raw)
}

fn xml_plan_patch(t: &CstTree, nid: NodeId, req: PatchReq<'_>) -> Result<PatchPlan, EE> {
    if !t.is_kind(nid, SK::XML_ELEMENT) {
        return Ok(PatchPlan::Default);
    }
    Ok(match req {
        PatchReq::Leaf { seg, value } if seg.starts_with('@') || seg == "#text" => {
            let text = value.map(|(v, _)| xml_spec_scalar_str(v)).transpose()?;
            let must_exist = value.is_none_or(|(_, m)| m);
            if let Some(attr) = seg.strip_prefix('@') {
                if let Some(val) = text {
                    if must_exist
                        && XmlElement::tag_node(t, nid)
                            .and_then(|tag| XmlAttrList::find_attr(t, tag, attr.as_bytes()))
                            .is_none()
                    {
                        return Err(EE::NotFound);
                    }
                    PatchPlan::SetFact(FE::XmlAttr {
                        name: String::from(attr),
                        value: val,
                    })
                } else {
                    PatchPlan::DeleteFact(FS::XmlAttr(String::from(attr)))
                }
            } else {
                PatchPlan::ReplaceRaw {
                    target: nid,
                    raw: build_updated_xml_text_raw(t, nid, text.as_deref(), must_exist)?,
                }
            }
        }
        PatchReq::Replace { value, .. }
            if !matches!(value, VS::Array(_)) && !element_attrs(t, nid).is_empty() =>
        {
            PatchPlan::ReplaceRaw {
                target: nid,
                raw: render_xml_spec_string(elem_tag_str(t, nid)?, value)?,
            }
        }
        PatchReq::Remove {
            last: Some(EditStep::Key(_)),
        } => PatchPlan::DeleteNodes {
            nodes: same_name_siblings(t, nid)
                .map(|(_, s)| {
                    s.into_iter()
                        .filter_map(|(_, n)| (n != nid).then_some(n))
                        .collect()
                })
                .unwrap_or_default(),
            then_add: false,
        },
        _ => PatchPlan::Default,
    })
}

fn xml_extract_subtree_doc(
    t: &CstTree,
    nid: NodeId,
    last: Option<EditStep<'_>>,
) -> Option<(Vec<u8>, bool)> {
    (t.is_kind(nid, SK::XML_ELEMENT)
        && (matches!(last, Some(EditStep::Index(_)))
            || same_name_siblings(t, nid).is_none_or(|(_, s)| s.len() <= 1)))
    .then(|| {
        let mut buf = Vec::new();
        t.render_subtree_into(nid, &mut buf);
        (buf, true)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_bytes_rejects_malformed_xml() {
        let drv = XmlCstAdapter;
        assert!(
            drv.validate_bytes(b"<root><a k=\"1\">ok</a></root>")
                .is_ok()
        );
        assert!(drv.validate_bytes(b"<root><a></root>").is_err());
        assert!(drv.validate_bytes(b"<a:root/>").is_err());
        assert!(drv.validate_bytes(b"<root a=\"1\" a=\"2\"/>").is_err());
    }
}
