//! YAML 1.2 alias, anchor, and merge-key (`<<`) unsharing and materialization helpers.

#![forbid(unsafe_code)]

use alloc::{
    collections::{BTreeMap, BTreeSet},
    string::String,
    vec,
    vec::Vec,
};

use super::build::{clone_and_patch_block_scalar, is_block_scalar_node, shift_yaml_subtree_indent};
use super::edit::{
    check_yaml_depth_for_subtree, decoded_entry_key, ensure_node_ends_with_nl,
    promote_compact_first_entry, resolve_yaml_insert_index,
};
use super::facts::is_inside_implicit_block_key;
use super::format::build_flow_from_node;
use super::{
    YamlCstAdapter, alias_bytes, anchor_bytes, block_indent_col, compact_next_entry,
    ensure_sep_nl_with_inline, entry_key_node, entry_sep_token, entry_value_node,
    extract_same_line_comments, flow_item_trivia, is_block_container, is_delimited_flow_container,
    is_node_missing_nl, key_ends_with_unspaced_prop, node_anchor_token, node_base_indent_col,
    node_decorations, scalar_payload_token, spaces_trivia, synth_mapping_entry,
};
use crate::model::cst::driver::{MutationKind as MK, Position, UnshareEvent};
use crate::model::cst::editor::BatchEditor;
use crate::model::cst::helpers::{
    clone_subtree, detect_newline_with_ancestors, ensure_trailing_nl, has_nl, node_outer_trivia,
    node_parent_and_slot, resolve_value_node,
};
use crate::model::cst::layout::{DelimitedFlow as DF, EditError as EE, IndentedBlock as IB};
use crate::model::cst::tree::{ChildId, CstTree, NodeId, node_flags as NF};
use crate::model::cst::trivia::{CommentPolicy, is_multiline_interior};
use crate::model::cst::{CstLimitError, SyntaxKind as SK};

const MAX_UNSHARE_CLONED_NODES: usize = 65_536;
const MAX_UNSHARE_CLONED_BYTES: usize = 16 * 1024 * 1024;

#[derive(Default)]
pub(super) struct CloneBudget {
    nodes: usize,
    bytes: usize,
}

impl CloneBudget {
    fn charge_subtree(&mut self, tree: &CstTree, root: NodeId) -> Result<(), EE> {
        let mut stack = vec![ChildId::node(root)?];
        while let Some(cid) = stack.pop() {
            if let Some(tid) = cid.as_token() {
                self.nodes = self.nodes.saturating_add(1);
                let add = tree.token_bytes(tid).len()
                    + tree
                        .leading_trivia(tid)
                        .iter()
                        .map(|p| tree.trivia_bytes(*p).len())
                        .sum::<usize>()
                    + tree
                        .trailing_trivia(tid)
                        .iter()
                        .map(|p| tree.trivia_bytes(*p).len())
                        .sum::<usize>();
                self.bytes = self.bytes.saturating_add(add);
            } else if let Some(nid) = cid.as_node() {
                self.nodes = self.nodes.saturating_add(1);
                stack.extend(tree.children_of(nid).iter().rev().copied());
            }
            if self.nodes > MAX_UNSHARE_CLONED_NODES || self.bytes > MAX_UNSHARE_CLONED_BYTES {
                return Err(EE::Limit(CstLimitError::NodeLimitExceeded));
            }
        }
        Ok(())
    }
}

/// Walks branch nodes in postorder from `roots` (left-to-right children before parents).
fn walk_postorder(tree: &CstTree, roots: Vec<NodeId>, mut visit: impl FnMut(NodeId)) {
    let mut stack: Vec<(NodeId, bool)> = roots.into_iter().rev().map(|n| (n, false)).collect();
    while let Some((nid, done)) = stack.pop() {
        if done {
            visit(nid);
        } else {
            stack.push((nid, true));
            stack.extend(
                tree.children_of(nid)
                    .iter()
                    .rev()
                    .filter_map(|c| c.as_node().map(|n| (n, false))),
            );
        }
    }
}

/// Walks branch nodes in preorder from `roots`, stopping early when `visit` returns `false`.
pub(super) fn walk_preorder(
    tree: &CstTree,
    mut stack: Vec<NodeId>,
    mut visit: impl FnMut(NodeId) -> bool,
) {
    while let Some(nid) = stack.pop() {
        if !visit(nid) {
            break;
        }
        stack.extend(
            tree.children_of(nid)
                .iter()
                .rev()
                .filter_map(|c| c.as_node()),
        );
    }
}

/// Walks every `ENTRY` reachable through `map_nid`'s `<<` merge keys in precedence order.
fn walk_merge_entries(
    tree: &CstTree,
    map_nid: NodeId,
    mut on_entry: impl FnMut(NodeId, ChildId, &str) -> bool,
) {
    let mut stack: Vec<(NodeId, String)> = tree
        .children_of(map_nid)
        .iter()
        .rev()
        .filter_map(|c| {
            let en = c
                .as_node()
                .filter(|&n| tree.is_kind(n, SK::YAML_MERGE_KEY))?;
            Some((entry_value_node(tree, en)?, String::new()))
        })
        .collect();
    let mut visited = Vec::new();
    while let Some((cur, mut anc)) = stack.pop() {
        if visited.len() > 64 || visited.contains(&cur) {
            continue;
        }
        visited.push(cur);
        match tree.kind_of(cur) {
            Some(SK::YAML_ALIAS) => {
                if let Ok((name, target)) = find_anchor_for_alias(tree, cur) {
                    if anc.is_empty() {
                        anc = name;
                    }
                    stack.push((target, anc));
                }
            }
            Some(SK::SEQUENCE) => {
                for &c in tree.children_of(cur).iter().rev() {
                    if let Some(el) = c.as_node().and_then(|item| entry_value_node(tree, item)) {
                        stack.push((el, anc.clone()));
                    }
                }
            }
            Some(SK::MAPPING) => {
                let mut nested = Vec::new();
                for &c in tree.children_of(cur) {
                    let Some(en) = c.as_node() else { continue };
                    match tree.kind_of(en) {
                        Some(SK::ENTRY) => {
                            if !on_entry(en, c, &anc) {
                                return;
                            }
                        }
                        Some(SK::YAML_MERGE_KEY) => {
                            if let Some(mv) = entry_value_node(tree, en) {
                                nested.push(mv);
                            }
                        }
                        _ => {}
                    }
                }
                for mv in nested.into_iter().rev() {
                    stack.push((mv, anc.clone()));
                }
            }
            _ => {}
        }
    }
}

pub(super) fn prepare_mutation(
    tree: &mut CstTree,
    mut target: ChildId,
    kind: MK,
    allow_unshare: bool,
    unshared: &mut Vec<UnshareEvent>,
) -> Result<ChildId, EE> {
    let mut budget = CloneBudget::default();
    if let Ok(val_nid) = resolve_value_node(tree, target, entry_value_node)
        && tree.is_kind(val_nid, SK::YAML_ALIAS)
    {
        let (name, anchor_node) = find_anchor_for_alias(tree, val_nid)?;
        if !allow_unshare {
            return Err(EE::AliasUnshare);
        }
        let was_direct = target.as_node() == Some(val_nid);
        let new_nid = materialize_alias_site_budgeted(tree, val_nid, anchor_node, &mut budget)?;
        unshared.push(UnshareEvent {
            anchor: name,
            reason: "unshared YAML alias target",
        });
        if was_direct {
            target = ChildId::node(new_nid)?;
        }
    }

    let Ok(anchor_root) = resolve_value_node(tree, target, entry_value_node)
        .or_else(|_| target.as_node().ok_or(EE::InvalidTarget))
    else {
        return Ok(target);
    };
    if !matches!(kind, MK::RenameKey) && is_inside_implicit_block_key(tree, anchor_root) {
        return Err(EE::LayoutConflict);
    }

    let mut seen_anchored: BTreeSet<NodeId> = BTreeSet::new();
    let mut anchored: Vec<(NodeId, String)> = Vec::new();
    let mut push_anc = |t: &CstTree, nid: NodeId| {
        if let Some(name) = anchor_name_of(t, nid)
            && seen_anchored.insert(nid)
        {
            anchored.push((nid, name));
        }
    };
    let parent = tree.parent_of(anchor_root);
    let entry_key = matches!(tree.kind_of(parent), Some(SK::ENTRY | SK::YAML_MERGE_KEY))
        .then(|| entry_key_node(tree, parent))
        .flatten();
    let mut roots = Vec::new();
    if matches!(kind, MK::DeleteEntry | MK::RenameKey)
        && let Some(kn) = entry_key.filter(|&k| k != anchor_root || matches!(kind, MK::RenameKey))
    {
        roots.push(kn);
    }
    if matches!(kind, MK::ValueReplace | MK::DeleteEntry | MK::LayoutConvert) {
        roots.push(anchor_root);
    }
    walk_postorder(tree, roots, |nid| push_anc(tree, nid));
    push_anc(tree, anchor_root);
    if !matches!(
        kind,
        MK::FactMutate {
            is_yaml_anchor: true
        }
    ) {
        let mut cur = parent;
        while !cur.is_none() && !tree.is_kind(cur, SK::YAML_DOCUMENT) {
            push_anc(tree, cur);
            cur = tree.parent_of(cur);
        }
    }

    if !anchored.is_empty()
        && let Some(doc) = enclosing_document(tree, anchor_root)
    {
        let refs_by_target = find_live_aliases_for_anchors(tree, doc, &anchored);
        for ((anc_nid, anc_name), refs) in anchored.into_iter().zip(refs_by_target) {
            if refs.is_empty() {
                continue;
            }
            if !allow_unshare {
                return Err(EE::AliasUnshare);
            }
            for alias_site in refs.into_iter().rev() {
                if tree.is_node_reachable_from_root(alias_site)
                    && !tree.is_ancestor_of(anc_nid, alias_site)
                {
                    materialize_alias_site_budgeted(tree, alias_site, anc_nid, &mut budget)?;
                }
            }
            unshared.push(UnshareEvent {
                anchor: anc_name,
                reason: "unshared aliases referencing mutated anchor",
            });
        }
    }

    if matches!(kind, MK::DeleteEntry | MK::RenameKey) && tree.is_kind(parent, SK::ENTRY) {
        let map_nid = tree.parent_of(parent);
        if tree.is_kind(map_nid, SK::MAPPING)
            && tree.node_has_flag(map_nid, NF::MERGED_MAP)
            && let Some(kb) =
                decoded_entry_key(tree, ChildId::node(parent)?).map(|c| c.into_owned())
            && let Ok(key_str) = core::str::from_utf8(&kb)
            && find_inherited_merge_entry(tree, map_nid, key_str).is_some()
        {
            if !allow_unshare {
                return Err(EE::AliasUnshare);
            }
            expand_and_remove_merge_keys(tree, map_nid, unshared, &mut budget)?;
        }
    }
    Ok(target)
}

fn expand_and_remove_merge_keys(
    tree: &mut CstTree,
    map_nid: NodeId,
    unshared: &mut Vec<UnshareEvent>,
    budget: &mut CloneBudget,
) -> Result<(), EE> {
    let mut seen_keys: BTreeSet<Vec<u8>> = tree
        .children_of(map_nid)
        .iter()
        .filter_map(|&c| {
            let en = c.as_node().filter(|&n| tree.is_kind(n, SK::ENTRY))?;
            Some(decoded_entry_key(tree, ChildId::node(en).ok()?)?.into_owned())
        })
        .collect();
    let mut to_materialize = Vec::new();
    walk_merge_entries(tree, map_nid, |en, cid, anc| {
        if let Some(kb) = decoded_entry_key(tree, cid).map(|k| k.into_owned())
            && seen_keys.insert(kb)
        {
            to_materialize.push((en, String::from(anc)));
        }
        true
    });
    for (src_entry, anchor) in to_materialize {
        materialize_inherited_entry_budgeted(tree, map_nid, src_entry, budget)?;
        unshared.push(UnshareEvent {
            anchor,
            reason: "expanded YAML merge key before delete/rename",
        });
    }
    let merge_indices: Vec<usize> = tree
        .children_of(map_nid)
        .iter()
        .enumerate()
        .filter_map(|(i, c)| {
            c.as_node()
                .filter(|&n| tree.is_kind(n, SK::YAML_MERGE_KEY))
                .map(|_| i)
        })
        .collect();
    let is_flow = is_delimited_flow_container(tree, map_nid);
    for idx in merge_indices.into_iter().rev() {
        BatchEditor::run(tree, |ed| {
            if is_flow {
                DF::delete_item(ed, map_nid, idx, CommentPolicy::PreserveDetached)
            } else {
                let items = DF::item_indices(ed.tree(), map_nid);
                let next_compact = compact_next_entry(ed.tree(), map_nid, &items, idx);
                IB::delete_item(ed, map_nid, idx, CommentPolicy::PreserveDetached)?;
                if let Some(next_en) = next_compact {
                    promote_compact_first_entry(ed, map_nid, next_en)?;
                }
                Ok(())
            }
        })?;
    }
    if let Some(fl) = tree.node(map_nid).map(|n| n.flags & !NF::MERGED_MAP) {
        BatchEditor::run(tree, |ed| {
            ed.set_node_kind_flags(map_nid, SK::MAPPING, fl);
            Ok(())
        })?;
    }
    Ok(())
}

pub(super) fn enclosing_document(tree: &CstTree, mut nid: NodeId) -> Option<NodeId> {
    while !nid.is_none() {
        if tree.is_kind(nid, SK::YAML_DOCUMENT) {
            return Some(nid);
        }
        nid = tree.parent_of(nid);
    }
    None
}

pub(super) fn anchor_name_of(tree: &CstTree, nid: NodeId) -> Option<String> {
    core::str::from_utf8(anchor_bytes(tree, nid)?)
        .ok()
        .map(String::from)
}

pub(super) fn enclosing_anchor_name(tree: &CstTree, mut nid: NodeId) -> Option<String> {
    while !nid.is_none() && !tree.is_kind(nid, SK::YAML_DOCUMENT) {
        if let Some(name) = anchor_name_of(tree, nid) {
            return Some(name);
        }
        nid = tree.parent_of(nid);
    }
    None
}

fn has_anchor(tree: &CstTree, nid: NodeId, name: &[u8]) -> bool {
    anchor_bytes(tree, nid) == Some(name)
}

pub(super) fn find_anchor_for_alias(
    tree: &CstTree,
    alias_nid: NodeId,
) -> Result<(String, NodeId), EE> {
    let tid = tree.first_token(alias_nid).ok_or(EE::InvalidTarget)?;
    let name_bytes = tree
        .token_bytes(tid)
        .strip_prefix(b"*")
        .ok_or(EE::SyntaxError)?;
    let name = String::from(core::str::from_utf8(name_bytes).map_err(|_| EE::SyntaxError)?);
    let doc = enclosing_document(tree, alias_nid).ok_or(EE::InvalidTarget)?;
    let mut latest = None;
    walk_preorder(tree, vec![doc], |cur| {
        if cur == alias_nid {
            return false;
        }
        if has_anchor(tree, cur, name_bytes) {
            latest = Some(cur);
        }
        true
    });
    Ok((name, latest.ok_or(EE::SyntaxError)?))
}

fn find_live_aliases_for_anchors(
    tree: &CstTree,
    doc: NodeId,
    targets: &[(NodeId, String)],
) -> Vec<Vec<NodeId>> {
    let mut target_by_nid: BTreeMap<NodeId, usize> = BTreeMap::new();
    let mut active: BTreeMap<&[u8], Option<usize>> = BTreeMap::new();
    for (idx, (nid, name)) in targets.iter().enumerate() {
        target_by_nid.insert(*nid, idx);
        active.insert(name.as_bytes(), None);
    }
    let mut refs_by_target: Vec<Vec<NodeId>> = vec![Vec::new(); targets.len()];
    walk_preorder(tree, vec![doc], |cur| {
        if let Some(name) = anchor_bytes(tree, cur)
            && let Some(slot) = active.get_mut(name)
        {
            *slot = target_by_nid.get(&cur).copied();
        } else if tree.is_kind(cur, SK::YAML_ALIAS)
            && let Some(name) = alias_bytes(tree, cur)
            && let Some(&Some(idx)) = active.get(name)
        {
            refs_by_target[idx].push(cur);
        }
        true
    });
    refs_by_target
}

pub(super) fn find_inherited_merge_entry(
    tree: &CstTree,
    map_nid: NodeId,
    key: &str,
) -> Option<(NodeId, String)> {
    let mut found = None;
    walk_merge_entries(tree, map_nid, |en, cid, anc| {
        if decoded_entry_key(tree, cid).is_some_and(|k| k.as_ref() == key.as_bytes()) {
            found = Some((en, String::from(anc)));
            return false;
        }
        true
    });
    found
}

pub(super) fn materialize_alias_site(
    tree: &mut CstTree,
    alias_site: NodeId,
    anchor_node: NodeId,
) -> Result<NodeId, EE> {
    let mut budget = CloneBudget::default();
    materialize_alias_site_budgeted(tree, alias_site, anchor_node, &mut budget)
}

fn materialize_alias_site_budgeted(
    tree: &mut CstTree,
    alias_site: NodeId,
    anchor_node: NodeId,
    budget: &mut CloneBudget,
) -> Result<NodeId, EE> {
    budget.charge_subtree(tree, anchor_node)?;
    let (parent, slot) = node_parent_and_slot(tree, alias_site)?;
    check_yaml_depth_for_subtree(tree, parent, tree, anchor_node)?;
    let (in_flow, is_entry) = (
        tree.node_has_flag(parent, NF::FLOW),
        tree.kind_of(parent).is_some_and(SK::is_entry_or_item),
    );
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

    BatchEditor::run(tree, |ed| {
        let new_nid = if in_flow && (anc_is_block || anc_is_bs) {
            build_flow_from_node(ed, anchor_node, &alias_lead, &alias_trail, true, 0)?
        } else if anc_is_block {
            let src_col = block_indent_col(ed.tree(), anchor_node) as isize;
            let dst_col = if is_entry {
                ensure_sep_nl_with_inline(ed, parent, alias_inline, nl)?;
                node_base_indent_col(ed.tree(), parent) + step
            } else {
                node_base_indent_col(ed.tree(), alias_site)
            };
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
            if is_node_missing_nl(ed.tree(), anchor_node, &last_body_trail) {
                last_body_trail.push(ed.nl(nl)?);
            }
            let cloned = clone_subtree(
                ed,
                None,
                anchor_node,
                skip_anc,
                &first_body_lead,
                &last_body_trail,
            )?;
            shift_yaml_subtree_indent(ed, cloned, dst_col as isize - src_col, dst_col + 1, true)?;
            cloned
        } else {
            let mut out_trail = alias_trail;
            let cloned = if anc_is_bs {
                clone_and_patch_block_scalar(
                    ed,
                    None,
                    anchor_node,
                    skip_anc,
                    &alias_lead,
                    &mut out_trail,
                )?
            } else {
                clone_subtree(ed, None, anchor_node, skip_anc, &alias_lead, &out_trail)?
            };
            if !in_flow {
                let (sb, db) = (
                    node_base_indent_col(ed.tree(), anchor_node) as isize,
                    node_base_indent_col(ed.tree(), parent) as isize,
                );
                shift_yaml_subtree_indent(ed, cloned, db - sb, (db.max(0) as usize) + 1, false)?;
            }
            cloned
        };
        ed.replace_subtree(parent, slot, ChildId::node(new_nid)?);
        Ok(new_nid)
    })
}

pub(super) fn materialize_inherited_entry(
    tree: &mut CstTree,
    target_map: NodeId,
    source_entry: NodeId,
) -> Result<NodeId, EE> {
    let mut budget = CloneBudget::default();
    materialize_inherited_entry_budgeted(tree, target_map, source_entry, &mut budget)
}

fn materialize_inherited_entry_budgeted(
    tree: &mut CstTree,
    target_map: NodeId,
    source_entry: NodeId,
    budget: &mut CloneBudget,
) -> Result<NodeId, EE> {
    budget.charge_subtree(tree, source_entry)?;
    check_yaml_depth_for_subtree(tree, target_map, tree, source_entry)?;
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
        return BatchEditor::run(tree, |ed| {
            let (lead, trail) = flow_item_trivia(ed, ml, dst_col, nl)?;
            let kn = entry_key_node(ed.tree(), source_entry).ok_or(EE::InvalidTarget)?;
            let vn = entry_value_node(ed.tree(), source_entry).ok_or(EE::InvalidTarget)?;
            let fk = build_flow_from_node(ed, kn, &lead, &[], true, 0)?;
            let cl = if ed.tree().is_kind(kn, SK::YAML_ALIAS) {
                vec![ed.sp()?]
            } else {
                Vec::new()
            };
            let fv = build_flow_from_node(ed, vn, &[], &trail, true, 0)?;
            let sp = ed.sp()?;
            let new_en = synth_mapping_entry(ed, SK::ENTRY, NF::FLOW, fk, &cl, &[sp], fv)?;
            DF::insert_item(ed, target_map, insert_idx, new_en, true)?;
            Ok(new_en)
        });
    }
    let dst_col = block_indent_col(tree, target_map) as isize;
    let prev = DF::last_item_index(tree, target_map).and_then(|i| tree.child_node(target_map, i));
    let src_is_flow = is_delimited_flow_container(tree, src_map);
    BatchEditor::run(tree, |ed| {
        let new_en = if src_is_flow {
            let kn = entry_key_node(ed.tree(), source_entry).ok_or(EE::InvalidTarget)?;
            let vn = entry_value_node(ed.tree(), source_entry).ok_or(EE::InvalidTarget)?;
            let skip_key_anc = node_anchor_token(ed.tree(), kn);
            let val_empty = ed.tree().is_kind(vn, SK::SCALAR)
                && scalar_payload_token(ed.tree(), vn)
                    .is_some_and(|(_, t)| ed.tree().token_bytes(t).is_empty())
                && node_decorations(ed.tree(), vn)
                    .into_iter()
                    .all(|t| Some(t) == skip_val_anc);
            let colon_sp = key_ends_with_unspaced_prop(ed.tree(), kn, false)
                || ed.tree().is_kind(kn, SK::YAML_ALIAS);
            let (lead, trail) = (
                spaces_trivia(ed, dst_col.max(0) as usize, false)?,
                vec![ed.nl(nl)?],
            );
            let new_k = clone_subtree(ed, None, kn, skip_key_anc, &lead, &[])?;
            let cl = if colon_sp { vec![ed.sp()?] } else { Vec::new() };
            let ct = if val_empty {
                Vec::new()
            } else {
                vec![ed.sp()?]
            };
            let new_v = clone_subtree(ed, None, vn, skip_val_anc, &[], &trail)?;
            synth_mapping_entry(ed, SK::ENTRY, 0, new_k, &cl, &ct, new_v)?
        } else {
            let src_col = if is_block_container(ed.tree(), src_map) {
                block_indent_col(ed.tree(), src_map) as isize
            } else {
                0
            };
            let skip_anc_had_nl =
                skip_val_anc.is_some_and(|t| has_nl(ed.tree().trailing_trivia(t)));
            let lead = spaces_trivia(ed, src_col.max(0) as usize, false)?;
            let trail = if is_node_missing_nl(ed.tree(), source_entry, &[]) {
                vec![ed.nl(nl)?]
            } else {
                Vec::new()
            };
            let skip = DF::item_comma_token(ed.tree(), source_entry).or(skip_val_anc);
            let cloned = clone_subtree(ed, None, source_entry, skip, &lead, &trail)?;
            if skip_anc_had_nl && let Some(sep) = entry_sep_token(ed.tree(), cloned) {
                ensure_trailing_nl(ed, cloned, sep, nl, true)?;
            }
            shift_yaml_subtree_indent(
                ed,
                cloned,
                dst_col - src_col,
                (dst_col.max(0) as usize) + 1,
                true,
            )?;
            cloned
        };
        if let Some(p) = prev {
            ensure_node_ends_with_nl(ed, p, nl)?;
        }
        ed.push_child(target_map, ChildId::node(new_en)?);
        Ok(new_en)
    })
}
