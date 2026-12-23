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
    YamlCstAdapter, entry_colon_token, entry_key_node, entry_value_node,
    extract_same_line_comments, is_block_container, is_delimited_flow_container, item_dash_token,
    node_anchor_token, node_base_indent_col,
};
use crate::model::cst::driver::{MutationKind, Position, UnshareEvent};
use crate::model::cst::editor::BatchEditor;
use crate::model::cst::helpers::{
    clone_subtree, detect_newline_with_ancestors, resolve_value_node,
};
use crate::model::cst::layout::{DelimitedFlow, EditError, IndentedBlock};
use crate::model::cst::tree::{ChildId, CstTree, NodeId, TriviaKind, node_flags};
use crate::model::cst::trivia::is_multiline_interior;
use crate::model::cst::{SyntaxKind, TokenKind};

pub(super) fn prepare_mutation(
    tree: &mut CstTree,
    mut target: ChildId,
    kind: MutationKind,
    allow_unshare: bool,
    unshared: &mut Vec<UnshareEvent>,
) -> Result<ChildId, EditError> {
    // 1. Direct alias target (`*anc`) check.
    if let Ok(val_nid) = resolve_value_node(tree, target, entry_value_node)
        && tree
            .node(val_nid)
            .is_some_and(|n| n.syntax_kind() == SyntaxKind::YAML_ALIAS)
    {
        let (name, anchor_node) = find_anchor_for_alias(tree, val_nid)?;
        if !allow_unshare {
            return Err(EditError::AliasUnshare);
        }
        let was_direct_val = target.as_node() == Some(val_nid);
        let new_nid = materialize_alias_site(tree, val_nid, anchor_node)?;
        unshared.push(UnshareEvent {
            anchor: name,
            reason: "unshared YAML alias target",
        });
        if was_direct_val {
            target = ChildId::node(new_nid)?;
        }
    }

    // 2. Referenced `&anchor` check across affected nodes (ancestors + subtree if replacing/deleting).
    let target_nid = resolve_value_node(tree, target, entry_value_node)
        .or_else(|_| target.as_node().ok_or(EditError::InvalidTarget))
        .ok();
    let Some(anchor_root) = target_nid else {
        return Ok(target);
    };
    if !matches!(kind, MutationKind::RenameKey) && is_inside_implicit_block_key(tree, anchor_root) {
        return Err(EditError::LayoutConflict);
    }
    let mut anchored: Vec<(NodeId, String)> = Vec::new();
    let check_subtree = matches!(
        kind,
        MutationKind::ValueReplace | MutationKind::DeleteEntry | MutationKind::LayoutConvert
    );
    let check_ancestors = !matches!(
        kind,
        MutationKind::FactMutate {
            is_yaml_anchor: true,
        }
    );
    if check_subtree {
        let mut stack = vec![anchor_root];
        while let Some(nid) = stack.pop() {
            if let Some(name) = anchor_name_of(tree, nid)
                && !anchored.iter().any(|(id, _)| *id == nid)
            {
                anchored.push((nid, name));
            }
            for &c in tree.children_of(nid).iter().rev() {
                if let Some(cn) = c.as_node() {
                    stack.push(cn);
                }
            }
        }
    } else if let Some(name) = anchor_name_of(tree, anchor_root) {
        anchored.push((anchor_root, name));
    }
    if check_ancestors {
        let mut cur = tree
            .node(anchor_root)
            .map_or(NodeId::NONE, |n| NodeId(n.parent));
        while let Some(n) = tree.node(cur) {
            if n.syntax_kind() == SyntaxKind::YAML_DOCUMENT {
                break;
            }
            if let Some(name) = anchor_name_of(tree, cur)
                && !anchored.iter().any(|(id, _)| *id == cur)
            {
                anchored.push((cur, name));
            }
            cur = NodeId(n.parent);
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
    while let Some(n) = tree.node(nid) {
        if n.syntax_kind() == SyntaxKind::YAML_DOCUMENT {
            return Some(nid);
        }
        nid = NodeId(n.parent);
    }
    None
}

pub(super) fn anchor_name_of(tree: &CstTree, nid: NodeId) -> Option<String> {
    let at = node_anchor_token(tree, nid)?;
    let raw = tree.token_bytes(at);
    let name = raw.strip_prefix(b"&").unwrap_or(raw);
    core::str::from_utf8(name).ok().map(String::from)
}

pub(super) fn enclosing_anchor_name(tree: &CstTree, mut nid: NodeId) -> Option<String> {
    while let Some(n) = tree.node(nid) {
        if n.syntax_kind() == SyntaxKind::YAML_DOCUMENT {
            break;
        }
        if let Some(name) = anchor_name_of(tree, nid) {
            return Some(name);
        }
        nid = NodeId(n.parent);
    }
    None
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
    let name = core::str::from_utf8(name_bytes)
        .map_err(|_| EditError::SyntaxError)
        .map(String::from)?;
    let doc = enclosing_document(tree, alias_nid).ok_or(EditError::InvalidTarget)?;
    let mut stack = vec![doc];
    let mut latest = None;
    while let Some(cur) = stack.pop() {
        if cur == alias_nid {
            break;
        }
        if let Some(at) = node_anchor_token(tree, cur)
            && tree.token_bytes(at).strip_prefix(b"&") == Some(name_bytes)
        {
            latest = Some(cur);
        }
        for &c in tree.children_of(cur).iter().rev() {
            if let Some(cn) = c.as_node() {
                stack.push(cn);
            }
        }
    }
    let anchor_node = latest.ok_or(EditError::SyntaxError)?;
    Ok((name, anchor_node))
}

fn find_live_aliases_for_anchor(
    tree: &CstTree,
    anchor_nid: NodeId,
    anchor_name: &[u8],
) -> Vec<NodeId> {
    let Some(doc) = enclosing_document(tree, anchor_nid) else {
        return Vec::new();
    };
    let mut stack = vec![doc];
    let mut seen_def = false;
    let mut refs = Vec::new();
    while let Some(cur) = stack.pop() {
        if cur == anchor_nid {
            seen_def = true;
        } else if seen_def {
            if let Some(at) = node_anchor_token(tree, cur)
                && tree.token_bytes(at).strip_prefix(b"&") == Some(anchor_name)
            {
                // Redefined by a later anchor of the same name; later aliases bind there.
                break;
            }
            if tree
                .node(cur)
                .is_some_and(|n| n.syntax_kind() == SyntaxKind::YAML_ALIAS)
                && let Some(tid) = tree.first_token(cur)
                && tree.token_bytes(tid).strip_prefix(b"*") == Some(anchor_name)
            {
                refs.push(cur);
            }
        }
        for &c in tree.children_of(cur).iter().rev() {
            if let Some(cn) = c.as_node() {
                stack.push(cn);
            }
        }
    }
    refs
}

pub(super) fn find_inherited_merge_entry(
    tree: &CstTree,
    map_nid: NodeId,
    key: &str,
) -> Option<(NodeId, String)> {
    let mut stack = Vec::new();
    for &c in tree.children_of(map_nid).iter().rev() {
        if let Some(en) = c.as_node()
            && tree
                .node(en)
                .is_some_and(|n| n.syntax_kind() == SyntaxKind::YAML_MERGE_KEY)
            && let Some(mv) = entry_value_node(tree, en)
        {
            stack.push((mv, String::new()));
        }
    }
    let mut visited = Vec::new();
    while let Some((cur, mut anc_name)) = stack.pop() {
        if visited.len() > 64 || visited.contains(&cur) {
            continue;
        }
        visited.push(cur);
        match tree.node(cur)?.syntax_kind() {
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
                    if let Some(item) = c.as_node()
                        && let Some(el) = entry_value_node(tree, item)
                    {
                        stack.push((el, anc_name.clone()));
                    }
                }
            }
            SyntaxKind::MAPPING => {
                let mut nested = Vec::new();
                for &c in tree.children_of(cur) {
                    let Some(en) = c.as_node() else { continue };
                    match tree.node(en)?.syntax_kind() {
                        SyntaxKind::ENTRY => {
                            if decoded_entry_key(tree, c)
                                .is_some_and(|k| k.as_ref() == key.as_bytes())
                            {
                                return Some((en, anc_name));
                            }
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
    let parent = NodeId(
        tree.node(alias_site)
            .ok_or(EditError::InvalidTarget)?
            .parent,
    );
    let cid = ChildId::node(alias_site)?;
    let slot = tree
        .children_of(parent)
        .iter()
        .position(|&c| c == cid)
        .ok_or(EditError::InvalidTarget)?;
    let in_flow = tree
        .node(parent)
        .is_some_and(|n| n.has_flag(node_flags::FLOW));
    let is_entry = tree
        .node(parent)
        .is_some_and(|n| n.syntax_kind().is_entry_or_item());
    let nl = detect_newline_with_ancestors(tree, alias_site);
    let step = YamlCstAdapter::detect_indent_step(tree, alias_site);
    let skip_anc = node_anchor_token(tree, anchor_node);

    let alias_lead = tree
        .first_token(alias_site)
        .map(|t| tree.leading_trivia(t).to_vec())
        .unwrap_or_default();
    let alias_trail = tree
        .last_token(alias_site)
        .map(|t| tree.trailing_trivia(t).to_vec())
        .unwrap_or_default();
    let alias_inline = tree
        .last_token(alias_site)
        .map(|t| extract_same_line_comments(tree, t))
        .unwrap_or_default();

    let anc_is_block = is_block_container(tree, anchor_node);
    let anc_is_bs = is_block_scalar_node(tree, anchor_node);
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
        if is_entry
            && let Some(sep) =
                entry_colon_token(ed.tree(), parent).or_else(|| item_dash_token(ed.tree(), parent))
        {
            let mut tr = ed.tree().trailing_trivia(sep).to_vec();
            while tr.last().is_some_and(|p| p.kind().is_horizontal_ws()) {
                tr.pop();
            }
            if !tr.iter().any(|p| p.kind() == TriviaKind::Newline) {
                tr.extend(alias_inline);
                tr.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
                ed.replace_trivia_in(parent, sep, None, Some(tr));
            }
        }
        // Keep the first non-anchor token's own indentation so shift_indent_delta moves it cleanly.
        let first_body_lead = ed
            .tree()
            .children_of(anchor_node)
            .iter()
            .find_map(|c| {
                if let Some(t) = c.as_token() {
                    (Some(t) != skip_anc).then_some(t)
                } else {
                    c.as_node().and_then(|n| ed.tree().first_token(n))
                }
            })
            .map(|t| ed.tree().leading_trivia(t).to_vec())
            .unwrap_or_default();
        let mut last_body_trail = ed
            .tree()
            .last_token(anchor_node)
            .map(|t| ed.tree().trailing_trivia(t).to_vec())
            .unwrap_or_default();
        if !ed
            .tree()
            .last_token(anchor_node)
            .is_some_and(|t| matches!(ed.tree().token_bytes(t).last(), Some(b'\n' | b'\r')))
            && !last_body_trail
                .iter()
                .any(|p| p.kind() == TriviaKind::Newline)
        {
            last_body_trail.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
        }
        let cloned = clone_subtree(
            &mut ed,
            None,
            anchor_node,
            skip_anc,
            &first_body_lead,
            &last_body_trail,
        )?;
        let delta = dst_col as isize - src_col;
        shift_yaml_subtree_indent(&mut ed, cloned, delta, dst_col + 1, true)?;
        cloned
    } else {
        let mut out_trail = alias_trail;
        if anc_is_bs
            && ed
                .tree()
                .last_token(anchor_node)
                .is_some_and(|t| matches!(ed.tree().token_bytes(t).last(), Some(b'\n' | b'\r')))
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
            let src_base = node_base_indent_col(ed.tree(), anchor_node) as isize;
            let dst_base = node_base_indent_col(ed.tree(), parent) as isize;
            let delta = dst_base - src_base;
            let min_flow = (dst_base.max(0) as usize) + 1;
            shift_yaml_subtree_indent(&mut ed, cloned, delta, min_flow, false)?;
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
    let src_map = NodeId(
        tree.node(source_entry)
            .ok_or(EditError::InvalidTarget)?
            .parent,
    );
    let nl = detect_newline_with_ancestors(tree, target_map);
    let skip_val_anc =
        entry_value_node(tree, source_entry).and_then(|vn| node_anchor_token(tree, vn));

    if is_delimited_flow_container(tree, target_map) {
        let insert_idx = resolve_yaml_insert_index(tree, target_map, Position::Last)?;
        let ml = is_multiline_interior(tree, target_map);
        let dst_col = node_base_indent_col(tree, target_map)
            + YamlCstAdapter::detect_indent_step(tree, target_map);
        let mut ed = BatchEditor::new(tree);
        let (mut lead, mut trail) = (Vec::new(), Vec::new());
        if ml {
            push_spaces_trivia(&mut ed, dst_col, true, &mut lead)?;
            trail.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
        }
        let kn = entry_key_node(ed.tree(), source_entry).ok_or(EditError::InvalidTarget)?;
        let vn = entry_value_node(ed.tree(), source_entry).ok_or(EditError::InvalidTarget)?;
        let fk = build_flow_from_node(&mut ed, kn, &lead, &[], true, 0)?;
        let sp = ed.make_synth_trivia(TriviaKind::Space, b" ")?;
        let col = ed.alloc_synth_token(TokenKind::PUNCT, 0, b":", &[], &[sp])?;
        let fv = build_flow_from_node(&mut ed, vn, &[], &trail, true, 0)?;
        let new_en = ed.alloc_synth_node(
            SyntaxKind::ENTRY,
            node_flags::FLOW,
            0,
            &[ChildId::node(fk)?, ChildId::token(col)?, ChildId::node(fv)?],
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
    let delta = dst_col - src_col;
    let items = DelimitedFlow::item_indices(tree, target_map);
    let prev = items
        .last()
        .and_then(|&i| tree.children_of(target_map)[i].as_node());
    let mut lead = Vec::new();
    let mut trail = Vec::new();
    let mut ed = BatchEditor::new(tree);
    push_spaces_trivia(&mut ed, src_col.max(0) as usize, false, &mut lead)?;
    if !ed
        .tree()
        .last_token(source_entry)
        .is_some_and(|t| matches!(ed.tree().token_bytes(t).last(), Some(b'\n' | b'\r')))
    {
        trail.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
    }
    let skip_comma = DelimitedFlow::item_comma_token(ed.tree(), source_entry);
    let cloned = clone_subtree(
        &mut ed,
        None,
        source_entry,
        skip_comma.or(skip_val_anc),
        &lead,
        &trail,
    )?;
    let min_flow = (dst_col.max(0) as usize) + 1;
    shift_yaml_subtree_indent(&mut ed, cloned, delta, min_flow, true)?;
    if let Some(p) = prev {
        ensure_node_ends_with_nl(&mut ed, p, nl)?;
    }
    let end = ed.tree().children_of(target_map).len();
    ed.splice_children(target_map, end..end, vec![ChildId::node(cloned)?]);
    ed.commit()?;
    Ok(cloned)
}
