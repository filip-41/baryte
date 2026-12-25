//! YAML 1.2 alias, anchor, and merge-key (`<<`) unsharing and materialization helpers.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use super::build::{is_block_scalar_node, push_spaces_trivia, shift_yaml_subtree_indent};
use super::edit::{decoded_entry_key, ensure_node_ends_with_nl, resolve_yaml_insert_index};
use super::facts::is_inside_implicit_block_key;
use super::format::build_flow_from_node;
use super::{
    YamlCstAdapter, entry_key_node, entry_sep_token, entry_value_node, extract_same_line_comments,
    is_block_container, is_delimited_flow_container, node_anchor_token, node_base_indent_col,
};
use crate::model::cst::SyntaxKind;
use crate::model::cst::driver::{MutationKind, Position, UnshareEvent};
use crate::model::cst::editor::BatchEditor;
use crate::model::cst::helpers::{
    clone_subtree, detect_newline_with_ancestors, ends_with_nl_byte, has_nl, node_outer_trivia,
    node_parent_and_slot, pop_trailing_hws, resolve_value_node,
};
use crate::model::cst::layout::{DelimitedFlow, EditError, IndentedBlock};
use crate::model::cst::tree::{ChildId, CstTree, NodeId, TriviaKind, node_flags};
use crate::model::cst::trivia::is_multiline_interior;

pub(super) fn prepare_mutation(
    tree: &mut CstTree,
    mut target: ChildId,
    kind: MutationKind,
    allow_unshare: bool,
    unshared: &mut Vec<UnshareEvent>,
) -> Result<ChildId, EditError> {
    if let Ok(val_nid) = resolve_value_node(tree, target, entry_value_node)
        && tree.is_kind(val_nid, SyntaxKind::YAML_ALIAS)
    {
        let (name, anchor_node) = find_anchor_for_alias(tree, val_nid)?;
        if !allow_unshare {
            return Err(EditError::AliasUnshare);
        }
        let was_direct = target.as_node() == Some(val_nid);
        let new_nid = materialize_alias_site(tree, val_nid, anchor_node)?;
        unshared.push(UnshareEvent {
            anchor: name,
            reason: "unshared YAML alias target",
        });
        if was_direct {
            target = ChildId::node(new_nid)?;
        }
    }

    let Ok(anchor_root) = resolve_value_node(tree, target, entry_value_node)
        .or_else(|_| target.as_node().ok_or(EditError::InvalidTarget))
    else {
        return Ok(target);
    };
    if !matches!(kind, MutationKind::RenameKey) && is_inside_implicit_block_key(tree, anchor_root) {
        return Err(EditError::LayoutConflict);
    }

    let mut anchored: Vec<(NodeId, String)> = Vec::new();
    let push_anc = |t: &CstTree, nid: NodeId, out: &mut Vec<(NodeId, String)>| {
        if let Some(name) = anchor_name_of(t, nid)
            && !out.iter().any(|(id, _)| *id == nid)
        {
            out.push((nid, name));
        }
    };
    if matches!(
        kind,
        MutationKind::ValueReplace | MutationKind::DeleteEntry | MutationKind::LayoutConvert
    ) {
        let mut stack = vec![anchor_root];
        while let Some(nid) = stack.pop() {
            push_anc(tree, nid, &mut anchored);
            stack.extend(
                tree.children_of(nid)
                    .iter()
                    .rev()
                    .filter_map(|c| c.as_node()),
            );
        }
    } else {
        push_anc(tree, anchor_root, &mut anchored);
    }
    if !matches!(
        kind,
        MutationKind::FactMutate {
            is_yaml_anchor: true
        }
    ) {
        let mut cur = tree.parent_of(anchor_root);
        while !cur.is_none() && !tree.is_kind(cur, SyntaxKind::YAML_DOCUMENT) {
            push_anc(tree, cur, &mut anchored);
            cur = tree.parent_of(cur);
        }
    }

    for (anc_nid, anc_name) in anchored {
        let refs = find_live_aliases_for_anchor(tree, anc_nid, anc_name.as_bytes());
        if refs.is_empty() {
            continue;
        }
        if !allow_unshare {
            return Err(EditError::AliasUnshare);
        }
        for alias_site in refs.into_iter().rev() {
            if tree.is_node_reachable_from_root(alias_site)
                && !tree.is_ancestor_of(anc_nid, alias_site)
            {
                materialize_alias_site(tree, alias_site, anc_nid)?;
            }
        }
        unshared.push(UnshareEvent {
            anchor: anc_name,
            reason: "unshared aliases referencing mutated anchor",
        });
    }
    Ok(target)
}

fn enclosing_document(tree: &CstTree, mut nid: NodeId) -> Option<NodeId> {
    while !nid.is_none() {
        if tree.is_kind(nid, SyntaxKind::YAML_DOCUMENT) {
            return Some(nid);
        }
        nid = tree.parent_of(nid);
    }
    None
}

pub(super) fn anchor_name_of(tree: &CstTree, nid: NodeId) -> Option<String> {
    let raw = tree.token_bytes(node_anchor_token(tree, nid)?);
    core::str::from_utf8(raw.strip_prefix(b"&").unwrap_or(raw))
        .ok()
        .map(String::from)
}

pub(super) fn enclosing_anchor_name(tree: &CstTree, mut nid: NodeId) -> Option<String> {
    while !nid.is_none() && !tree.is_kind(nid, SyntaxKind::YAML_DOCUMENT) {
        if let Some(name) = anchor_name_of(tree, nid) {
            return Some(name);
        }
        nid = tree.parent_of(nid);
    }
    None
}

fn has_anchor(tree: &CstTree, nid: NodeId, name: &[u8]) -> bool {
    node_anchor_token(tree, nid)
        .is_some_and(|at| tree.token_bytes(at).strip_prefix(b"&") == Some(name))
}

pub(super) fn find_anchor_for_alias(
    tree: &CstTree,
    alias_nid: NodeId,
) -> Result<(String, NodeId), EditError> {
    let tid = tree
        .first_token(alias_nid)
        .ok_or(EditError::InvalidTarget)?;
    let name_bytes = tree
        .token_bytes(tid)
        .strip_prefix(b"*")
        .ok_or(EditError::SyntaxError)?;
    let name = String::from(core::str::from_utf8(name_bytes).map_err(|_| EditError::SyntaxError)?);
    let doc = enclosing_document(tree, alias_nid).ok_or(EditError::InvalidTarget)?;
    let (mut stack, mut latest) = (vec![doc], None);
    while let Some(cur) = stack.pop() {
        if cur == alias_nid {
            break;
        }
        if has_anchor(tree, cur, name_bytes) {
            latest = Some(cur);
        }
        stack.extend(
            tree.children_of(cur)
                .iter()
                .rev()
                .filter_map(|c| c.as_node()),
        );
    }
    Ok((name, latest.ok_or(EditError::SyntaxError)?))
}

fn find_live_aliases_for_anchor(
    tree: &CstTree,
    anchor_nid: NodeId,
    anchor_name: &[u8],
) -> Vec<NodeId> {
    let Some(doc) = enclosing_document(tree, anchor_nid) else {
        return Vec::new();
    };
    let (mut stack, mut seen_def, mut refs) = (vec![doc], false, Vec::new());
    while let Some(cur) = stack.pop() {
        if cur == anchor_nid {
            seen_def = true;
        } else if seen_def {
            if has_anchor(tree, cur, anchor_name) {
                break;
            }
            if tree.is_kind(cur, SyntaxKind::YAML_ALIAS)
                && tree.first_token(cur).is_some_and(|tid| {
                    tree.token_bytes(tid).strip_prefix(b"*") == Some(anchor_name)
                })
            {
                refs.push(cur);
            }
        }
        stack.extend(
            tree.children_of(cur)
                .iter()
                .rev()
                .filter_map(|c| c.as_node()),
        );
    }
    refs
}

pub(super) fn find_inherited_merge_entry(
    tree: &CstTree,
    map_nid: NodeId,
    key: &str,
) -> Option<(NodeId, String)> {
    let mut stack: Vec<(NodeId, String)> = tree
        .children_of(map_nid)
        .iter()
        .rev()
        .filter_map(|c| {
            let en = c
                .as_node()
                .filter(|&n| tree.is_kind(n, SyntaxKind::YAML_MERGE_KEY))?;
            Some((entry_value_node(tree, en)?, String::new()))
        })
        .collect();
    let mut visited = Vec::new();
    while let Some((cur, mut anc_name)) = stack.pop() {
        if visited.len() > 64 || visited.contains(&cur) {
            continue;
        }
        visited.push(cur);
        match tree.kind_of(cur)? {
            SyntaxKind::YAML_ALIAS => {
                if let Ok((name, target)) = find_anchor_for_alias(tree, cur) {
                    if anc_name.is_empty() {
                        anc_name = name;
                    }
                    stack.push((target, anc_name));
                }
            }
            SyntaxKind::SEQUENCE => {
                for &c in tree.children_of(cur).iter().rev() {
                    if let Some(el) = c.as_node().and_then(|item| entry_value_node(tree, item)) {
                        stack.push((el, anc_name.clone()));
                    }
                }
            }
            SyntaxKind::MAPPING => {
                let mut nested = Vec::new();
                for &c in tree.children_of(cur) {
                    let Some(en) = c.as_node() else { continue };
                    match tree.kind_of(en)? {
                        SyntaxKind::ENTRY
                            if decoded_entry_key(tree, c)
                                .is_some_and(|k| k.as_ref() == key.as_bytes()) =>
                        {
                            return Some((en, anc_name));
                        }
                        SyntaxKind::YAML_MERGE_KEY => {
                            if let Some(mv) = entry_value_node(tree, en) {
                                nested.push(mv);
                            }
                        }
                        _ => {}
                    }
                }
                for mv in nested.into_iter().rev() {
                    stack.push((mv, anc_name.clone()));
                }
            }
            _ => {}
        }
    }
    None
}

pub(super) fn materialize_alias_site(
    tree: &mut CstTree,
    alias_site: NodeId,
    anchor_node: NodeId,
) -> Result<NodeId, EditError> {
    let (parent, slot) = node_parent_and_slot(tree, alias_site)?;
    let in_flow = tree.node_has_flag(parent, node_flags::FLOW);
    let is_entry = tree
        .kind_of(parent)
        .is_some_and(SyntaxKind::is_entry_or_item);
    let (nl, step, skip_anc) = (
        detect_newline_with_ancestors(tree, alias_site),
        YamlCstAdapter::detect_indent_step(tree, alias_site),
        node_anchor_token(tree, anchor_node),
    );
    let (alias_lead, alias_trail) = node_outer_trivia(tree, alias_site);
    let alias_inline = tree
        .last_token(alias_site)
        .map(|t| extract_same_line_comments(tree, t))
        .unwrap_or_default();
    let (anc_is_block, anc_is_bs) = (
        is_block_container(tree, anchor_node),
        is_block_scalar_node(tree, anchor_node),
    );

    let mut ed = BatchEditor::new(tree);
    let new_nid = if in_flow && (anc_is_block || anc_is_bs) {
        build_flow_from_node(&mut ed, anchor_node, &alias_lead, &alias_trail, true, 0)?
    } else if anc_is_block {
        let src_col = IndentedBlock::detect_indent_info(ed.tree(), anchor_node).indent_col as isize;
        let dst_col = if is_entry {
            node_base_indent_col(ed.tree(), parent) + step
        } else {
            node_base_indent_col(ed.tree(), alias_site)
        };
        if is_entry && let Some(sep) = entry_sep_token(ed.tree(), parent) {
            let mut tr = ed.tree().trailing_trivia(sep).to_vec();
            pop_trailing_hws(&mut tr);
            if !has_nl(&tr) {
                tr.extend(alias_inline);
                tr.push(ed.nl(nl)?);
                ed.set_trail(parent, sep, tr);
            }
        }
        let first_body_lead = ed
            .tree()
            .children_of(anchor_node)
            .iter()
            .find_map(|c| {
                c.as_token()
                    .filter(|&t| Some(t) != skip_anc)
                    .or_else(|| c.as_node().and_then(|n| ed.tree().first_token(n)))
            })
            .map(|t| ed.tree().leading_trivia(t).to_vec())
            .unwrap_or_default();
        let (_, mut last_body_trail) = node_outer_trivia(ed.tree(), anchor_node);
        if !ed
            .tree()
            .last_token(anchor_node)
            .is_some_and(|t| ends_with_nl_byte(ed.tree().token_bytes(t)))
            && !has_nl(&last_body_trail)
        {
            last_body_trail.push(ed.nl(nl)?);
        }
        let cloned = clone_subtree(
            &mut ed,
            None,
            anchor_node,
            skip_anc,
            &first_body_lead,
            &last_body_trail,
        )?;
        shift_yaml_subtree_indent(
            &mut ed,
            cloned,
            dst_col as isize - src_col,
            dst_col + 1,
            true,
        )?;
        cloned
    } else {
        let mut out_trail = alias_trail;
        if anc_is_bs
            && ed
                .tree()
                .last_token(anchor_node)
                .is_some_and(|t| ends_with_nl_byte(ed.tree().token_bytes(t)))
            && out_trail
                .last()
                .is_some_and(|p| p.kind() == TriviaKind::Newline)
        {
            out_trail.pop();
        }
        let cloned = clone_subtree(
            &mut ed,
            None,
            anchor_node,
            skip_anc,
            &alias_lead,
            &out_trail,
        )?;
        if !in_flow {
            let (sb, db) = (
                node_base_indent_col(ed.tree(), anchor_node) as isize,
                node_base_indent_col(ed.tree(), parent) as isize,
            );
            shift_yaml_subtree_indent(&mut ed, cloned, db - sb, (db.max(0) as usize) + 1, false)?;
        }
        cloned
    };
    ed.replace_subtree(parent, slot, ChildId::node(new_nid)?);
    ed.commit()?;
    Ok(new_nid)
}

pub(super) fn materialize_inherited_entry(
    tree: &mut CstTree,
    target_map: NodeId,
    source_entry: NodeId,
) -> Result<NodeId, EditError> {
    let (src_map, nl) = (
        tree.parent_of(source_entry),
        detect_newline_with_ancestors(tree, target_map),
    );
    let skip_val_anc =
        entry_value_node(tree, source_entry).and_then(|vn| node_anchor_token(tree, vn));
    if is_delimited_flow_container(tree, target_map) {
        let insert_idx = resolve_yaml_insert_index(tree, target_map, Position::Last)?;
        let ml = is_multiline_interior(tree, target_map);
        let dst_col = node_base_indent_col(tree, target_map)
            + YamlCstAdapter::detect_indent_step(tree, target_map);
        let (mut ed, mut lead, mut trail) = (BatchEditor::new(tree), Vec::new(), Vec::new());
        if ml {
            push_spaces_trivia(&mut ed, dst_col, true, &mut lead)?;
            trail.push(ed.nl(nl)?);
        }
        let kn = entry_key_node(ed.tree(), source_entry).ok_or(EditError::InvalidTarget)?;
        let vn = entry_value_node(ed.tree(), source_entry).ok_or(EditError::InvalidTarget)?;
        let fk = build_flow_from_node(&mut ed, kn, &lead, &[], true, 0)?;
        let sp = ed.sp()?;
        let col = ed.synth_punct(b":", &[], &[sp])?;
        let fv = build_flow_from_node(&mut ed, vn, &[], &trail, true, 0)?;
        let new_en = ed.alloc_synth_node(
            SyntaxKind::ENTRY,
            node_flags::FLOW,
            0,
            &[ChildId::node(fk)?, col, ChildId::node(fv)?],
        )?;
        DelimitedFlow::insert_item(&mut ed, target_map, insert_idx, new_en, true)?;
        ed.commit()?;
        return Ok(new_en);
    }
    let dst_col = IndentedBlock::detect_indent_info(tree, target_map).indent_col as isize;
    let src_col = if is_block_container(tree, src_map) {
        IndentedBlock::detect_indent_info(tree, src_map).indent_col as isize
    } else {
        0
    };
    let prev = DelimitedFlow::last_item_index(tree, target_map)
        .and_then(|i| tree.children_of(target_map)[i].as_node());
    let (mut lead, mut trail, mut ed) = (Vec::new(), Vec::new(), BatchEditor::new(tree));
    push_spaces_trivia(&mut ed, src_col.max(0) as usize, false, &mut lead)?;
    if !ed
        .tree()
        .last_token(source_entry)
        .is_some_and(|t| ends_with_nl_byte(ed.tree().token_bytes(t)))
    {
        trail.push(ed.nl(nl)?);
    }
    let skip = DelimitedFlow::item_comma_token(ed.tree(), source_entry).or(skip_val_anc);
    let cloned = clone_subtree(&mut ed, None, source_entry, skip, &lead, &trail)?;
    shift_yaml_subtree_indent(
        &mut ed,
        cloned,
        dst_col - src_col,
        (dst_col.max(0) as usize) + 1,
        true,
    )?;
    if let Some(p) = prev {
        ensure_node_ends_with_nl(&mut ed, p, nl)?;
    }
    ed.push_child(target_map, ChildId::node(cloned)?);
    ed.commit()?;
    Ok(cloned)
}
