//! YAML 1.2 [`CstEditDriver`] implementation: path resolution, style-preserving value edits,
//! insertions, comment-policy deletions, renames, reorders, Δ-indent `move_node`, and
//! `Flow <-> Block` layout conversions.

#![forbid(unsafe_code)]

use alloc::borrow::Cow;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use super::anchors::{
    anchor_name_of, enclosing_anchor_name, find_anchor_for_alias, find_inherited_merge_entry,
    materialize_alias_site, materialize_inherited_entry, prepare_mutation,
};
use super::build::{
    YamlBuildCtx, YamlValueBuilder, clone_node_decorations, format_scalar_value,
    import_raw_yaml_entry, is_block_scalar_node, push_spaces_trivia, shift_yaml_subtree_indent,
};
use super::facts::{
    check_scalar_tag_compat, doc_start_marker, empty_lead_needs_nl, ensure_doc_marker_sep,
    guard_yaml_root_bom, is_empty_null_scalar, mutate_yaml_comment, mutate_yaml_decoration,
    next_token_needs_nl, reconcile_prev_sep_trivia,
};
use super::format::{format_block_to_flow, format_flow_to_block};
use super::parse::parse_yaml_cst;
use super::project::{decode_scalar_token, project_yaml_tape};
use super::scalar::{
    Chomping, ScalarFmtCtx, YamlScalarStyle, format_yaml_string_ctx, parse_block_scalar_header,
};
use super::{
    YamlCstAdapter, detect_token_style, entry_colon_token, entry_key_node, entry_sep_token,
    entry_value_node, extract_same_line_comments, flow_open_punct_index, is_block_container,
    is_compact_in_seq_item, is_delimited_flow_container, is_flow_container,
    key_ends_with_unspaced_prop, node_base_indent_col, node_decorations, node_tag_token,
    pack_yaml_meta, root_value_node, scalar_payload_token, style_from_flags, subtree_has_comments,
};
use crate::model::TreeTape;
use crate::model::cst::driver::{
    CstEditDriver, DeleteOutcome, EditStep, FactEdit, FactSelector, HoistedComment, InsertSpec,
    MutationKind, Position, UnshareEvent, ValueSpec,
};
use crate::model::cst::editor::{BatchEditor, TapeProvenance};
use crate::model::cst::helpers::{
    apply_hoisted_comment, clone_subtree, compute_hoisted_comment, detect_newline_with_ancestors,
    ends_with_nl_byte, ensure_trailing_nl, has_comment, has_nl, move_slot_in_parent,
    node_outer_trivia, node_parent_and_slot, replace_single_token, resolve_entry_in_container,
    resolve_position_in_slots, resolve_value_node, splice_reordered_slots, validate_comment_ctrl,
    validate_permutation,
};
use crate::model::cst::layout::{DelimitedFlow, EditError, IndentedBlock};
use crate::model::cst::source::SourceBuf;
use crate::model::cst::tree::{
    ChildId, CstTree, IndexKeyKind, NodeId, TokenId, TriviaKind, TriviaPiece, node_flags,
    token_flags,
};
use crate::model::cst::trivia::{CommentPolicy, classify_item_leading, is_multiline_interior};
use crate::model::cst::{SyntaxKind, TokenKind};
use crate::model::facts::TreeFacts;

fn unshare_alias(
    tree: &mut CstTree,
    alias_site: NodeId,
    anchor_node: NodeId,
    anchor: String,
    reason: &'static str,
    allow_unshare: bool,
    unshared: &mut Vec<UnshareEvent>,
) -> Result<NodeId, EditError> {
    if !allow_unshare {
        return Err(EditError::AliasUnshare);
    }
    let new_nid = materialize_alias_site(tree, alias_site, anchor_node)?;
    unshared.push(UnshareEvent { anchor, reason });
    Ok(new_nid)
}

fn unshare_inherited(
    tree: &mut CstTree,
    target_map: NodeId,
    source_node: NodeId,
    anchor: String,
    allow_unshare: bool,
    unshared: &mut Vec<UnshareEvent>,
) -> Result<NodeId, EditError> {
    if !allow_unshare {
        return Err(EditError::AliasUnshare);
    }
    let new_en = materialize_inherited_entry(tree, target_map, source_node)?;
    unshared.push(UnshareEvent {
        anchor,
        reason: "materialized inherited merge key",
    });
    entry_value_node(tree, new_en).ok_or(EditError::InvalidTarget)
}

impl CstEditDriver for YamlCstAdapter {
    fn parse(&self, src: SourceBuf) -> Result<CstTree, EditError> {
        parse_yaml_cst(src)
    }

    fn validate_bytes(&self, bytes: &[u8]) -> Result<(), EditError> {
        core::str::from_utf8(bytes).map_err(|_| EditError::InvalidResult)?;
        Ok(())
    }

    fn project_tape<'t>(
        &self,
        tree: &'t CstTree,
    ) -> Result<(TreeTape<'t>, Option<TreeFacts>, Vec<TapeProvenance>), EditError> {
        project_yaml_tape(tree)
    }

    fn root_value_node(&self, tree: &CstTree) -> Option<NodeId> {
        root_value_node(tree)
    }

    fn resolve_step(
        &self,
        tree: &mut CstTree,
        cur: NodeId,
        step: EditStep<'_>,
    ) -> Result<NodeId, EditError> {
        match (tree.kind_of(cur).ok_or(EditError::InvalidTarget)?, step) {
            (SyntaxKind::MAPPING, EditStep::Key(k)) => {
                let en = find_yaml_entry(tree, cur, k).ok_or(EditError::NotFound)?;
                entry_value_node(tree, en).ok_or(EditError::InvalidTarget)
            }
            (SyntaxKind::SEQUENCE, EditStep::Index(i)) => {
                let ci = DelimitedFlow::nth_item_index(tree, cur, i).ok_or(EditError::NotFound)?;
                entry_value_node(
                    tree,
                    tree.children_of(cur)[ci]
                        .as_node()
                        .ok_or(EditError::InvalidTarget)?,
                )
                .ok_or(EditError::InvalidTarget)
            }
            _ => Err(EditError::NotFound),
        }
    }

    fn resolve_step_mut(
        &self,
        tree: &mut CstTree,
        mut cur: NodeId,
        step: EditStep<'_>,
        allow_unshare: bool,
        unshared: &mut Vec<UnshareEvent>,
    ) -> Result<NodeId, EditError> {
        if tree.is_kind(cur, SyntaxKind::YAML_ALIAS) {
            let (name, anchor_node) = find_anchor_for_alias(tree, cur)?;
            cur = unshare_alias(
                tree,
                cur,
                anchor_node,
                name,
                "unshared alias during path traversal",
                allow_unshare,
                unshared,
            )?;
        }
        match self.resolve_step(tree, cur, step) {
            Ok(next) => Ok(next),
            Err(EditError::NotFound)
                if let EditStep::Key(k) = step
                    && tree.is_kind(cur, SyntaxKind::MAPPING)
                    && tree.node_has_flag(cur, node_flags::MERGED_MAP) =>
            {
                let (src_entry, anchor_name) =
                    find_inherited_merge_entry(tree, cur, k).ok_or(EditError::NotFound)?;
                unshare_inherited(tree, cur, src_entry, anchor_name, allow_unshare, unshared)
            }
            Err(e) => Err(e),
        }
    }

    fn resolve_provenance_mut(
        &self,
        tree: &mut CstTree,
        prov: TapeProvenance,
        allow_unshare: bool,
        unshared: &mut Vec<UnshareEvent>,
    ) -> Result<ChildId, EditError> {
        match prov {
            TapeProvenance::Direct(cid) => tree
                .is_child_reachable_from_root(cid)
                .then_some(cid)
                .ok_or(EditError::NotFound),
            TapeProvenance::YamlAlias {
                alias_site,
                anchor_node,
            } => {
                if !tree.is_node_reachable_from_root(alias_site)
                    || !tree.is_node_reachable_from_root(anchor_node)
                {
                    return Err(EditError::NotFound);
                }
                let name = anchor_name_of(tree, anchor_node).unwrap_or_default();
                Ok(ChildId::node(unshare_alias(
                    tree,
                    alias_site,
                    anchor_node,
                    name,
                    "unshared YAML alias target",
                    allow_unshare,
                    unshared,
                )?)?)
            }
            TapeProvenance::YamlInherited {
                target_map,
                source_node,
            } => {
                if !tree.is_node_reachable_from_root(target_map)
                    || !tree.is_node_reachable_from_root(source_node)
                {
                    return Err(EditError::NotFound);
                }
                let anc = enclosing_anchor_name(tree, source_node).unwrap_or_default();
                Ok(ChildId::node(unshare_inherited(
                    tree,
                    target_map,
                    source_node,
                    anc,
                    allow_unshare,
                    unshared,
                )?)?)
            }
        }
    }

    fn prepare_mutation(
        &self,
        tree: &mut CstTree,
        target: ChildId,
        kind: MutationKind,
        allow_unshare: bool,
        unshared: &mut Vec<UnshareEvent>,
    ) -> Result<ChildId, EditError> {
        prepare_mutation(tree, target, kind, allow_unshare, unshared)
    }

    fn set(&self, tree: &mut CstTree, target: ChildId, value: ValueSpec) -> Result<(), EditError> {
        let val_nid = resolve_value_node(tree, target, entry_value_node)?;
        let (parent, child_idx) = node_parent_and_slot(tree, val_nid)?;
        let in_flow = tree.node_has_flag(parent, node_flags::FLOW);
        let missing_colon = matches!(
            tree.kind_of(parent),
            Some(SyntaxKind::ENTRY | SyntaxKind::YAML_MERGE_KEY)
        ) && entry_colon_token(tree, parent).is_none();

        if !missing_colon
            && tree.is_kind(val_nid, SyntaxKind::SCALAR)
            && value.is_scalar()
            && let Some((slot, tid)) = scalar_payload_token(tree, val_nid)
        {
            return self
                .set_scalar_in_place(tree, val_nid, parent, child_idx, slot, tid, in_flow, &value);
        }

        let parsed_raw = match &value {
            ValueSpec::Raw(raw) => Some(self.validate_raw_value(raw)?),
            _ => None,
        };
        let raw_is_block = parsed_raw
            .as_ref()
            .is_some_and(|p| root_value_node(p).is_some_and(|rv| is_block_container(p, rv)));
        let raw_is_bs = parsed_raw
            .as_ref()
            .is_some_and(|p| root_value_node(p).is_some_and(|rv| is_block_scalar_node(p, rv)));
        if in_flow && (raw_is_block || raw_is_bs) {
            return Err(EditError::LayoutConflict);
        }

        let decorations = node_decorations(tree, val_nid);
        if let Some(tag_tid) = node_tag_token(tree, val_nid) {
            let tag_bytes = tree.token_bytes(tag_tid);
            if let Some(ref parsed) = parsed_raw
                && let Some(rv) = root_value_node(parsed)
                && parsed.is_kind(rv, SyntaxKind::SCALAR)
                && node_tag_token(parsed, rv).is_none()
                && let Some((_, pt)) = scalar_payload_token(parsed, rv)
            {
                let raw = parsed.token_bytes(pt);
                let st = parsed
                    .token(pt)
                    .and_then(|t| detect_token_style(t, Some(raw)))
                    .unwrap_or(YamlScalarStyle::Plain);
                check_scalar_tag_compat(
                    tree,
                    val_nid,
                    tag_bytes,
                    raw,
                    st,
                    node_base_indent_col(parsed, rv),
                )?;
            } else if value.is_scalar() {
                let ctx0 = ScalarFmtCtx {
                    flow: in_flow,
                    policy: self.quoting_policy(),
                    block_indent: 0,
                    indent_step: 2,
                    nl: b"\n",
                };
                let (_, flags, bytes) = format_scalar_value(&value, None, None, ctx0)?;
                check_node_tag_bytes(tree, val_nid, flags, &bytes, 0)?;
            }
        }
        let is_entry = tree
            .kind_of(parent)
            .is_some_and(SyntaxKind::is_entry_or_item);
        let replacing_block = !in_flow
            && match &value {
                ValueSpec::Array(a) => !a.is_empty(),
                ValueSpec::Object(o) => !o.is_empty(),
                ValueSpec::Raw(_) => raw_is_block,
                _ => false,
            };
        let (mut lead, mut trail) = node_outer_trivia(tree, val_nid);
        if is_block_container(tree, val_nid) && !replacing_block && is_entry {
            lead.clear();
        }
        if trail.is_empty()
            && is_empty_null_scalar(tree, val_nid)
            && let Some(&last_dec) = decorations.last()
        {
            trail = tree.trailing_trivia(last_dec).to_vec();
        }
        let last_bs = tree
            .last_token(val_nid)
            .is_some_and(|t| ends_with_nl_byte(tree.token_bytes(t)));
        let next_needs_nl =
            !in_flow && !replacing_block && next_token_needs_nl(tree, parent, child_idx);
        let ctx = YamlBuildCtx::for_value_slot(tree, parent, *self);

        let mut ed = BatchEditor::new(tree);
        if !in_flow && empty_lead_needs_nl(ed.tree(), &lead) {
            lead.push(ed.nl(ctx.nl)?);
            if is_entry {
                push_spaces_trivia(&mut ed, ctx.indent_col + ctx.indent_step, false, &mut lead)?;
            }
        }
        if (last_bs || next_needs_nl) && !has_nl(&trail) {
            trail.push(ed.nl(ctx.nl)?);
        }
        if trail.first().is_some_and(|p| p.kind().is_comment()) {
            trail.insert(0, ed.sp()?);
        }
        if is_entry && let Some(sep) = entry_sep_token(ed.tree(), parent) {
            if replacing_block && decorations.is_empty() {
                ensure_trailing_nl(&mut ed, parent, sep, ctx.nl, true)?;
            } else if !replacing_block
                && let Some(old_tr) = reconcile_prev_sep_trivia(&mut ed, parent, sep, true)?
            {
                if let Some(np) = old_tr.iter().position(|p| p.kind() == TriviaKind::Newline) {
                    if has_comment(&old_tr[..np]) {
                        trail = old_tr[..np].to_vec();
                        trail.push(ed.nl(ctx.nl)?);
                    }
                } else if trail.is_empty() {
                    trail = old_tr;
                }
            }
        } else if let Some(dm) = doc_start_marker(ed.tree(), parent, child_idx) {
            ensure_doc_marker_sep(&mut ed, parent, dm, replacing_block, ctx.nl)?;
        }
        let synth_colon = missing_colon
            .then(|| {
                build_missing_colon(
                    &mut ed,
                    parent,
                    in_flow,
                    replacing_block && decorations.is_empty(),
                    ctx.indent_col,
                    ctx.nl,
                )
            })
            .transpose()?;
        let bctx = if replacing_block && is_entry {
            ctx.child_block()
        } else {
            ctx
        };
        let mut builder = YamlValueBuilder {
            ed: &mut ed,
            adapter: *self,
            ctx: bctx,
            depth: 0,
        };
        let new_val = match parsed_raw {
            Some(parsed) => builder.build_parsed_raw(&parsed, decorations, lead, trail)?,
            None => builder.build_value(&value, decorations, lead, trail)?,
        };
        let new_cid = ChildId::node(new_val)?;
        if let Some(colon_cid) = synth_colon {
            ed.splice_children(parent, child_idx..child_idx + 1, vec![colon_cid, new_cid]);
        } else {
            ed.replace_subtree(parent, child_idx, new_cid);
        }
        ed.commit()?;
        Ok(())
    }

    fn replace_raw(&self, tree: &mut CstTree, target: ChildId, raw: &str) -> Result<(), EditError> {
        self.set(tree, target, ValueSpec::Raw(String::from(raw)))
    }

    fn insert(
        &self,
        tree: &mut CstTree,
        container: ChildId,
        pos: Position,
        spec: InsertSpec,
    ) -> Result<NodeId, EditError> {
        let c_nid = container.as_node().ok_or(EditError::InvalidTarget)?;
        let ckind = tree.kind_of(c_nid).ok_or(EditError::InvalidTarget)?;
        if !matches!(ckind, SyntaxKind::MAPPING | SyntaxKind::SEQUENCE) {
            return Err(EditError::InvalidTarget);
        }
        if is_delimited_flow_container(tree, c_nid) {
            if DelimitedFlow::first_item_index(tree, c_nid).is_none()
                && is_empty_flow_in_block_parent(tree, c_nid)
            {
                return self.insert_upgrading_empty_flow(tree, c_nid, ckind, spec);
            }
            return self.insert_flow(tree, c_nid, ckind, pos, spec);
        }
        if is_block_container(tree, c_nid) {
            return self.insert_block(tree, c_nid, ckind, pos, spec);
        }
        Err(EditError::InvalidTarget)
    }

    fn delete(
        &self,
        tree: &mut CstTree,
        target: ChildId,
        policy: CommentPolicy,
    ) -> Result<DeleteOutcome, EditError> {
        let (container, child_idx, entry_nid) = resolve_entry_in_container(tree, target)?;
        let deleted_first_token = tree.first_token(entry_nid);
        let hoisted = compute_hoisted_comment(tree, container, child_idx, entry_nid, policy);
        if is_delimited_flow_container(tree, container) {
            let mut ed = BatchEditor::new(tree);
            DelimitedFlow::delete_item(&mut ed, container, child_idx, policy)?;
            ed.commit()?;
            return Ok(DeleteOutcome {
                deleted_first_token,
                hoisted,
            });
        }
        if !is_block_container(tree, container) {
            return Err(EditError::InvalidTarget);
        }
        let items = DelimitedFlow::item_indices(tree, container);
        if items.len() <= 1 {
            if !is_doc_root_container(tree, container) {
                return Err(EditError::LayoutConflict);
            }
            let ckind = tree.kind_of(container).ok_or(EditError::InvalidTarget)?;
            let (open, close) = if ckind == SyntaxKind::MAPPING {
                (b"{", b"}")
            } else {
                (b"[", b"]")
            };
            let nl = detect_newline_with_ancestors(tree, container);
            let mut ed = BatchEditor::new(tree);
            apply_hoisted_comment(&mut ed, hoisted.as_ref());
            let ob = ed.synth_punct(open, &[], &[])?;
            let nl_p = ed.nl(nl)?;
            let cb = ed.synth_punct(close, &[], &[nl_p])?;
            ed.splice_children(container, child_idx..child_idx + 1, vec![ob, cb]);
            ed.set_node_kind_flags(container, ckind, node_flags::FLOW);
            ed.set_node_meta(container, 0);
            ed.commit()?;
            return Ok(DeleteOutcome {
                deleted_first_token,
                hoisted,
            });
        }
        let next_compact = (is_compact_in_seq_item(tree, container) && items[0] == child_idx)
            .then(|| {
                items
                    .get(1)
                    .and_then(|&i| tree.children_of(container)[i].as_node())
            })
            .flatten();
        let mut ed = BatchEditor::new(tree);
        IndentedBlock::delete_item(&mut ed, container, child_idx, policy)?;
        if let Some(next_en) = next_compact {
            strip_first_token_indent(&mut ed, next_en);
        }
        ed.commit()?;
        guard_yaml_root_bom(tree)?;
        Ok(DeleteOutcome {
            deleted_first_token,
            hoisted,
        })
    }

    fn rename(&self, tree: &mut CstTree, target: ChildId, new_key: &str) -> Result<(), EditError> {
        let (_, _, entry_nid) = resolve_entry_in_container(tree, target)?;
        let ek = tree.kind_of(entry_nid).ok_or(EditError::InvalidTarget)?;
        if !matches!(ek, SyntaxKind::ENTRY | SyntaxKind::YAML_MERGE_KEY) {
            return Err(EditError::InvalidTarget);
        }
        let key_nid = entry_key_node(tree, entry_nid)
            .filter(|&k| tree.is_kind(k, SyntaxKind::SCALAR))
            .ok_or(EditError::InvalidTarget)?;
        let (slot, tid) = scalar_payload_token(tree, key_nid).ok_or(EditError::InvalidTarget)?;
        let old = *tree.token(tid).ok_or(EditError::InvalidTarget)?;
        let in_flow = tree.node_has_flag(entry_nid, node_flags::FLOW);
        let ctx = ScalarFmtCtx {
            flow: in_flow,
            policy: self.quoting_policy(),
            block_indent: 0,
            indent_step: 2,
            nl: b"\n",
        };
        let (kind, flags, bytes) = format_yaml_string_ctx(
            new_key,
            detect_token_style(&old, Some(tree.token_bytes(tid))),
            true,
            ctx,
        );
        check_node_tag_bytes(tree, key_nid, flags, &bytes, 0)?;
        let was_empty = old.token_kind() == TokenKind::NULL && tree.token_bytes(tid).is_empty();
        let mut ed = BatchEditor::new(tree);
        let mut trailing_override = None;
        if was_empty {
            if slot > 0
                && let Some(prev_tid) = ed.tree().children_of(key_nid)[slot - 1].as_token()
            {
                trailing_override =
                    reconcile_prev_sep_trivia(&mut ed, key_nid, prev_tid, !in_flow)?;
            } else if !in_flow
                && slot == 0
                && let Some(qt) = ed
                    .tree()
                    .children_of(entry_nid)
                    .first()
                    .and_then(|c| c.as_token())
                    .filter(|&t| {
                        ed.tree().is_tok_kind(t, TokenKind::PUNCT)
                            && ed.tree().token_bytes(t) == b"?"
                    })
            {
                trailing_override = reconcile_prev_sep_trivia(&mut ed, entry_nid, qt, true)?;
            }
        } else if old.has_flag(token_flags::BLOCK_SCALAR)
            && ends_with_nl_byte(ed.tree().token_bytes(tid))
        {
            let mut tr = ed.tree().trailing_trivia(tid).to_vec();
            if !has_nl(&tr) {
                let nl = detect_newline_with_ancestors(ed.tree(), key_nid);
                tr.push(ed.nl(nl)?);
                trailing_override = Some(tr);
            }
        }
        replace_single_token(
            &mut ed,
            key_nid,
            slot,
            tid,
            kind,
            flags,
            bytes,
            trailing_override,
        )?;
        if ek == SyntaxKind::YAML_MERGE_KEY {
            let fl = ed.tree().node(entry_nid).map_or(0, |n| n.flags);
            ed.set_node_kind_flags(entry_nid, SyntaxKind::ENTRY, fl);
        }
        ed.commit()?;
        guard_yaml_root_bom(tree)
    }

    fn reorder(
        &self,
        tree: &mut CstTree,
        container: ChildId,
        new_order: &[usize],
    ) -> Result<(), EditError> {
        let c_nid = container.as_node().ok_or(EditError::InvalidTarget)?;
        if is_delimited_flow_container(tree, c_nid) {
            let mut ed = BatchEditor::new(tree);
            DelimitedFlow::reorder_items(&mut ed, c_nid, new_order)?;
            ed.commit()?;
            return Ok(());
        }
        if !is_block_container(tree, c_nid) {
            return Err(EditError::InvalidTarget);
        }
        let items = DelimitedFlow::item_indices(tree, c_nid);
        validate_permutation(items.len(), new_order)?;
        if items.is_empty() {
            return Ok(());
        }
        let reordered: Vec<NodeId> = new_order
            .iter()
            .map(|&ord| {
                tree.children_of(c_nid)[items[ord]]
                    .as_node()
                    .ok_or(EditError::InvalidTarget)
            })
            .collect::<Result<_, _>>()?;
        let (compact, col, nl) = (
            is_compact_in_seq_item(tree, c_nid),
            IndentedBlock::detect_indent_info(tree, c_nid).indent_col as usize,
            detect_newline_with_ancestors(tree, c_nid),
        );
        let old_first = tree.children_of(c_nid)[items[0]].as_node();
        let mut ed = BatchEditor::new(tree);
        for (pos, &en) in reordered.iter().enumerate() {
            if pos + 1 < reordered.len() {
                ensure_node_ends_with_nl(&mut ed, en, nl)?;
            }
            if compact {
                if pos == 0 && Some(en) != old_first {
                    strip_first_token_indent(&mut ed, en);
                } else if pos > 0 && Some(en) == old_first {
                    prepend_first_token_indent(&mut ed, en, col)?;
                }
            }
        }
        splice_reordered_slots(&mut ed, c_nid, &items, &reordered)?;
        ed.commit()?;
        guard_yaml_root_bom(tree)
    }

    fn move_node(
        &self,
        tree: &mut CstTree,
        src: ChildId,
        dst: ChildId,
        pos: Position,
        policy: CommentPolicy,
    ) -> Result<DeleteOutcome, EditError> {
        let out = self.move_yaml_entry(tree, src, dst, pos, policy)?;
        guard_yaml_root_bom(tree)?;
        Ok(out)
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
                validate_comment_ctrl(s)?;
                let sel = match fact {
                    FactEdit::HeadComment(_) => FactSelector::HeadComment,
                    FactEdit::InlineComment(_) => {
                        if s.contains(['\n', '\r']) {
                            return Err(EditError::UnspellableValue);
                        }
                        FactSelector::InlineComment
                    }
                    _ => FactSelector::FooterComment,
                };
                mutate_yaml_comment(tree, target, sel, Some(s))
            }
            FactEdit::YamlTag(t) => {
                Self::validate_tag(&t)?;
                mutate_yaml_decoration(tree, target, TokenKind::TAG, Some(&t))
            }
            FactEdit::YamlAnchor(a) => {
                let bare = a.strip_prefix('&').unwrap_or(&a);
                Self::validate_anchor_name(bare)?;
                mutate_yaml_decoration(tree, target, TokenKind::ANCHOR, Some(&format!("&{bare}")))
            }
            _ => Err(EditError::UnspellableValue),
        }
    }

    fn delete_fact(
        &self,
        tree: &mut CstTree,
        target: ChildId,
        sel: FactSelector,
    ) -> Result<(), EditError> {
        match sel {
            FactSelector::YamlTag => mutate_yaml_decoration(tree, target, TokenKind::TAG, None)?,
            FactSelector::YamlAnchor => {
                mutate_yaml_decoration(tree, target, TokenKind::ANCHOR, None)?
            }
            FactSelector::XmlAttr(_) | FactSelector::XmlNs(_) | FactSelector::XmlPi(_) => {
                return Err(EditError::UnspellableValue);
            }
            _ => mutate_yaml_comment(tree, target, sel, None)?,
        }
        guard_yaml_root_bom(tree)
    }

    fn flow_to_block(
        &self,
        tree: &mut CstTree,
        target: ChildId,
        indent: usize,
        tab: bool,
    ) -> Result<(), EditError> {
        if tab {
            return Err(EditError::LayoutConflict);
        }
        let nid = resolve_value_node(tree, target, entry_value_node)?;
        let mut ed = BatchEditor::new(tree);
        format_flow_to_block(&mut ed, nid, indent.max(1))?;
        ed.commit()?;
        Ok(())
    }

    fn block_to_flow(&self, tree: &mut CstTree, target: ChildId) -> Result<(), EditError> {
        let nid = resolve_value_node(tree, target, entry_value_node)?;
        let mut ed = BatchEditor::new(tree);
        format_block_to_flow(&mut ed, nid)?;
        ed.commit()?;
        Ok(())
    }

    fn reflow_root(&self, tree: &mut CstTree, indent: usize, tab: bool) -> Result<(), EditError> {
        match root_value_node(tree) {
            Some(rv) if is_flow_container(tree, rv) => {
                self.flow_to_block(tree, ChildId::node(rv)?, indent, tab)
            }
            _ => Ok(()),
        }
    }
}

fn check_node_tag_bytes(
    tree: &CstTree,
    nid: NodeId,
    flags: u8,
    bytes: &[u8],
    block_ind: usize,
) -> Result<(), EditError> {
    if let Some(tag_tid) = node_tag_token(tree, nid) {
        check_scalar_tag_compat(
            tree,
            nid,
            tree.token_bytes(tag_tid),
            bytes,
            style_from_flags(flags, Some(bytes)),
            block_ind,
        )?;
    }
    Ok(())
}

fn build_missing_colon(
    ed: &mut BatchEditor<'_>,
    parent: NodeId,
    in_flow: bool,
    block_nl: bool,
    indent_col: usize,
    nl: &[u8],
) -> Result<ChildId, EditError> {
    if in_flow {
        let c_lead = if entry_key_node(ed.tree(), parent)
            .is_some_and(|kn| key_ends_with_unspaced_prop(ed.tree(), kn, true))
        {
            vec![ed.sp()?]
        } else {
            Vec::new()
        };
        let sp = ed.sp()?;
        return Ok(ed.synth_punct(b":", &c_lead, &[sp])?);
    }
    if let Some(key_nid) = entry_key_node(ed.tree(), parent) {
        ensure_node_ends_with_nl(ed, key_nid, nl)?;
    }
    let mut c_lead = Vec::new();
    push_spaces_trivia(ed, indent_col, false, &mut c_lead)?;
    let tr = if block_nl { ed.nl(nl)? } else { ed.sp()? };
    Ok(ed.synth_punct(b":", &c_lead, &[tr])?)
}

impl YamlCstAdapter {
    #[allow(clippy::too_many_arguments)]
    fn set_scalar_in_place(
        &self,
        tree: &mut CstTree,
        val_nid: NodeId,
        parent: NodeId,
        child_idx: usize,
        slot: usize,
        tid: TokenId,
        in_flow: bool,
        value: &ValueSpec,
    ) -> Result<(), EditError> {
        let old = *tree.token(tid).ok_or(EditError::InvalidTarget)?;
        let old_bytes = tree.token_bytes(tid).to_vec();
        let nl = detect_newline_with_ancestors(tree, val_nid);
        let step = Self::detect_indent_step(tree, val_nid);
        let block_ind = node_base_indent_col(tree, val_nid) + step;
        let (kind, flags, bytes) = format_scalar_value(
            value,
            detect_token_style(&old, Some(&old_bytes)),
            Some(&old_bytes),
            ScalarFmtCtx {
                flow: in_flow,
                policy: self.quoting_policy(),
                block_indent: block_ind,
                indent_step: step,
                nl,
            },
        )?;
        check_node_tag_bytes(tree, val_nid, flags, &bytes, block_ind)?;
        let was_empty = old.token_kind() == TokenKind::NULL && old_bytes.is_empty();
        let (was_bs, now_bs) = (
            old.has_flag(token_flags::BLOCK_SCALAR),
            (flags & token_flags::BLOCK_SCALAR) != 0,
        );
        let next_needs_nl = !in_flow && !now_bs && next_token_needs_nl(tree, parent, child_idx);
        let (mut ed, mut lead_ov, mut trail_ov) = (BatchEditor::new(tree), None, None);
        if was_empty {
            if !in_flow && empty_lead_needs_nl(ed.tree(), ed.tree().leading_trivia(tid)) {
                let mut l = ed.tree().leading_trivia(tid).to_vec();
                l.push(ed.nl(nl)?);
                if ed
                    .tree()
                    .kind_of(parent)
                    .is_some_and(SyntaxKind::is_entry_or_item)
                {
                    push_spaces_trivia(&mut ed, block_ind, false, &mut l)?;
                }
                lead_ov = Some(l);
            }
            let (mut cur_tr, mut tr_changed) = (ed.tree().trailing_trivia(tid).to_vec(), false);
            let stolen = if slot > 0
                && let Some(prev_tid) = ed.tree().children_of(val_nid)[slot - 1].as_token()
            {
                reconcile_prev_sep_trivia(&mut ed, val_nid, prev_tid, !in_flow)?
            } else if slot == 0
                && let Some(sep) = entry_sep_token(ed.tree(), parent)
            {
                reconcile_prev_sep_trivia(&mut ed, parent, sep, !in_flow)?
            } else {
                if slot == 0
                    && let Some(dm) = doc_start_marker(ed.tree(), parent, child_idx)
                {
                    ensure_doc_marker_sep(&mut ed, parent, dm, false, nl)?;
                }
                None
            };
            if let Some(prev_tr) = stolen
                && !has_nl(&cur_tr)
                && !has_comment(&cur_tr)
            {
                (cur_tr, tr_changed) = (prev_tr, true);
            }
            if cur_tr.first().is_some_and(|p| p.kind().is_comment()) {
                cur_tr.insert(0, ed.sp()?);
                tr_changed = true;
            }
            if next_needs_nl && !has_nl(&cur_tr) {
                cur_tr.push(ed.nl(nl)?);
                tr_changed = true;
            }
            if tr_changed {
                trail_ov = Some(cur_tr);
            }
        } else if was_bs && !now_bs && ends_with_nl_byte(&old_bytes) {
            let mut tr = ed.tree().trailing_trivia(tid).to_vec();
            if !has_nl(&tr) {
                tr.push(ed.nl(nl)?);
                trail_ov = Some(tr);
            }
        } else if !was_bs && now_bs && ends_with_nl_byte(&bytes) {
            let mut tr = ed.tree().trailing_trivia(tid).to_vec();
            if tr.last().is_some_and(|p| p.kind() == TriviaKind::Newline) {
                tr.pop();
                trail_ov = Some(tr);
            }
        }
        if let Some(l) = lead_ov {
            let t = trail_ov.unwrap_or_else(|| ed.tree().trailing_trivia(tid).to_vec());
            let repl = ed.alloc_synth_token(kind, flags, &bytes, &l, &t)?;
            ed.replace_subtree(val_nid, slot, ChildId::token(repl)?);
        } else {
            replace_single_token(&mut ed, val_nid, slot, tid, kind, flags, bytes, trail_ov)?;
        }
        ed.commit()?;
        Ok(())
    }

    fn build_insert_entry(
        &self,
        ed: &mut BatchEditor<'_>,
        ctx: &YamlBuildCtx,
        ckind: SyntaxKind,
        spec: InsertSpec,
        lead: Vec<TriviaPiece>,
        trail: Vec<TriviaPiece>,
    ) -> Result<NodeId, EditError> {
        if let InsertSpec::Raw(raw) = spec {
            return match ckind {
                SyntaxKind::MAPPING | SyntaxKind::SEQUENCE => {
                    import_raw_yaml_entry(ed, *self, ctx, ckind == SyntaxKind::MAPPING, &raw)
                }
                _ => Err(EditError::InvalidTarget),
            };
        }
        let mut vb = YamlValueBuilder {
            ed,
            adapter: *self,
            ctx: ctx.clone(),
            depth: 0,
        };
        match (ckind, spec) {
            (SyntaxKind::MAPPING, InsertSpec::Member { key, value }) if ctx.flow => {
                vb.build_flow_entry(&key, &value, lead, trail)
            }
            (SyntaxKind::MAPPING, InsertSpec::Member { key, value }) => {
                vb.build_block_entry(&key, &value, lead, trail)
            }
            (SyntaxKind::SEQUENCE, InsertSpec::Item(value)) if ctx.flow => {
                let vn = vb.build_value(&value, Vec::new(), lead, trail)?;
                Ok(vb.ed.alloc_synth_node(
                    SyntaxKind::ITEM,
                    node_flags::FLOW,
                    0,
                    &[ChildId::node(vn)?],
                )?)
            }
            (SyntaxKind::SEQUENCE, InsertSpec::Item(value)) => {
                vb.build_block_item(&value, lead, trail)
            }
            _ => Err(EditError::InvalidTarget),
        }
    }

    fn insert_flow(
        &self,
        tree: &mut CstTree,
        c_nid: NodeId,
        ckind: SyntaxKind,
        pos: Position,
        spec: InsertSpec,
    ) -> Result<NodeId, EditError> {
        let insert_idx = resolve_yaml_insert_index(tree, c_nid, pos)?;
        let ctx = YamlBuildCtx::for_container(tree, c_nid, *self);
        let (mut ed, mut lead, mut trail) = (BatchEditor::new(tree), Vec::new(), Vec::new());
        if ctx.multiline_flow {
            push_spaces_trivia(&mut ed, ctx.indent_col + ctx.indent_step, true, &mut lead)?;
            trail.push(ed.nl(ctx.nl)?);
        }
        let new_en = self.build_insert_entry(&mut ed, &ctx, ckind, spec, lead, trail)?;
        DelimitedFlow::insert_item(&mut ed, c_nid, insert_idx, new_en, true)?;
        ed.commit()?;
        Ok(new_en)
    }

    fn insert_upgrading_empty_flow(
        &self,
        tree: &mut CstTree,
        c_nid: NodeId,
        ckind: SyntaxKind,
        spec: InsertSpec,
    ) -> Result<NodeId, EditError> {
        let parent = tree.parent_of(c_nid);
        let step = Self::detect_indent_step(tree, c_nid);
        let child_col = node_base_indent_col(tree, parent) + step;
        let nl = detect_newline_with_ancestors(tree, c_nid);
        let decs = node_decorations(tree, c_nid);
        let tail_comment = tree
            .last_token(c_nid)
            .map(|lt| extract_same_line_comments(tree, lt))
            .unwrap_or_default();
        let ctx = YamlBuildCtx {
            flow: false,
            multiline_flow: false,
            indent_col: child_col,
            indent_step: step,
            nl,
            quoting: self.quoting_policy(),
        };

        let mut ed = BatchEditor::new(tree);
        if let Some(sep) = entry_sep_token(ed.tree(), parent) {
            let tr = if decs.is_empty() {
                let mut v = tail_comment.clone();
                v.push(ed.nl(nl)?);
                v
            } else {
                vec![ed.sp()?]
            };
            ed.set_trail(parent, sep, tr);
        }
        let mut last_dec_tr = tail_comment;
        last_dec_tr.push(ed.nl(nl)?);
        let (_, mut new_kids) = clone_node_decorations(&mut ed, &decs, &[], &last_dec_tr)?;
        let mut lead = Vec::new();
        push_spaces_trivia(&mut ed, child_col, false, &mut lead)?;
        let new_en = self.build_insert_entry(&mut ed, &ctx, ckind, spec, lead, Vec::new())?;
        new_kids.push(ChildId::node(new_en)?);
        let old_len = ed.tree().children_of(c_nid).len();
        ed.splice_children(c_nid, 0..old_len, new_kids);
        ed.set_node_kind_flags(c_nid, ckind, 0);
        ed.set_node_meta(
            c_nid,
            pack_yaml_meta(
                child_col.min(u16::MAX as usize) as u16,
                if ckind == SyntaxKind::SEQUENCE {
                    step.min(u16::MAX as usize) as u16
                } else {
                    0
                },
            ),
        );
        ed.commit()?;
        Ok(new_en)
    }

    fn insert_block(
        &self,
        tree: &mut CstTree,
        c_nid: NodeId,
        ckind: SyntaxKind,
        pos: Position,
        spec: InsertSpec,
    ) -> Result<NodeId, EditError> {
        let insert_idx = resolve_yaml_insert_index(tree, c_nid, pos)?;
        let ctx = YamlBuildCtx::for_container(tree, c_nid, *self);
        let items = DelimitedFlow::item_indices(tree, c_nid);
        let compact_first =
            is_compact_in_seq_item(tree, c_nid) && items.first().is_some_and(|&f| insert_idx <= f);
        let old_first = compact_first
            .then(|| {
                items
                    .first()
                    .and_then(|&i| tree.children_of(c_nid)[i].as_node())
            })
            .flatten();
        let prev = DelimitedFlow::prev_item_before(tree, c_nid, insert_idx);
        let is_raw = matches!(spec, InsertSpec::Raw(_));
        let (mut ed, mut lead) = (BatchEditor::new(tree), Vec::new());
        if !compact_first {
            push_spaces_trivia(&mut ed, ctx.indent_col, false, &mut lead)?;
        }
        let new_en = self.build_insert_entry(&mut ed, &ctx, ckind, spec, lead, Vec::new())?;
        if compact_first && is_raw {
            strip_first_token_indent(&mut ed, new_en);
        }
        if let Some(p) = prev {
            ensure_node_ends_with_nl(&mut ed, p, ctx.nl)?;
        }
        if let Some(of) = old_first {
            prepend_first_token_indent(&mut ed, of, ctx.indent_col)?;
        }
        ed.insert_child(c_nid, insert_idx, ChildId::node(new_en)?);
        ed.commit()?;
        Ok(new_en)
    }

    fn move_yaml_entry(
        &self,
        tree: &mut CstTree,
        src: ChildId,
        dst: ChildId,
        pos: Position,
        policy: CommentPolicy,
    ) -> Result<DeleteOutcome, EditError> {
        let (src_c, src_idx, entry_nid) = resolve_entry_in_container(tree, src)?;
        let dst_nid = dst.as_node().ok_or(EditError::InvalidTarget)?;
        if tree.kind_of(src_c) != tree.kind_of(dst_nid) || tree.is_ancestor_of(entry_nid, dst_nid) {
            return Err(EditError::InvalidTarget);
        }
        let insert_idx = resolve_yaml_insert_index(tree, dst_nid, pos)?;
        if src_c == dst_nid && (insert_idx == src_idx || insert_idx == src_idx + 1) {
            return Ok(DeleteOutcome::default());
        }
        let (src_block, dst_block) = (
            is_block_container(tree, src_c),
            is_block_container(tree, dst_nid),
        );
        if src_block
            && src_c != dst_nid
            && !is_doc_root_container(tree, src_c)
            && DelimitedFlow::item_indices(tree, src_c).len() <= 1
        {
            return Err(EditError::LayoutConflict);
        }
        if src_block && !dst_block && subtree_has_comments(tree, entry_nid, true) {
            return Err(EditError::LayoutConflict);
        }
        let deleted_first_token = tree.first_token(entry_nid);
        let hoisted = compute_hoisted_comment(tree, src_c, src_idx, entry_nid, policy);
        if src_block && dst_block {
            move_block_to_block(
                tree,
                src_c,
                src_idx,
                entry_nid,
                dst_nid,
                insert_idx,
                policy,
                deleted_first_token,
                hoisted,
            )
        } else if !src_block && !dst_block {
            move_flow_to_flow(
                tree,
                src_c,
                src_idx,
                entry_nid,
                dst_nid,
                insert_idx,
                policy,
                deleted_first_token,
                hoisted,
            )
        } else {
            Err(EditError::LayoutConflict)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn move_block_to_block(
    tree: &mut CstTree,
    src_c: NodeId,
    src_idx: usize,
    entry_nid: NodeId,
    dst_nid: NodeId,
    insert_idx: usize,
    policy: CommentPolicy,
    deleted_first_token: Option<TokenId>,
    hoisted: Option<HoistedComment>,
) -> Result<DeleteOutcome, EditError> {
    let src_col = IndentedBlock::detect_indent_info(tree, src_c).indent_col as isize;
    let dst_col = IndentedBlock::detect_indent_info(tree, dst_nid).indent_col as isize;
    let (delta, dst_nl) = (
        dst_col - src_col,
        detect_newline_with_ancestors(tree, dst_nid),
    );
    let (src_items, dst_items) = (
        DelimitedFlow::item_indices(tree, src_c),
        DelimitedFlow::item_indices(tree, dst_nid),
    );
    let src_compact_first =
        is_compact_in_seq_item(tree, src_c) && src_items.first().copied() == Some(src_idx);
    let src_next_compact = src_compact_first
        .then(|| {
            src_items
                .get(1)
                .and_then(|&i| tree.children_of(src_c)[i].as_node())
        })
        .flatten();
    let dst_compact_first = is_compact_in_seq_item(tree, dst_nid)
        && dst_items.first().is_some_and(|&f| insert_idx <= f);
    let dst_old_first = dst_compact_first
        .then(|| {
            dst_items
                .first()
                .and_then(|&i| tree.children_of(dst_nid)[i].as_node())
        })
        .flatten();
    let dst_prev = dst_items
        .iter()
        .copied()
        .rev()
        .find(|&i| i < insert_idx && (src_c != dst_nid || i != src_idx))
        .and_then(|i| tree.children_of(dst_nid)[i].as_node());

    let mut norm_lead = deleted_first_token
        .map(|ft| {
            let full = tree.leading_trivia(ft);
            full[classify_item_leading(full).detached_end..].to_vec()
        })
        .unwrap_or_default();
    let (_, mut norm_trail) = node_outer_trivia(tree, entry_nid);
    let last_bs = tree
        .last_token(entry_nid)
        .is_some_and(|t| ends_with_nl_byte(tree.token_bytes(t)));

    let mut ed = BatchEditor::new(tree);
    if src_compact_first && !dst_compact_first {
        push_spaces_trivia(&mut ed, src_col.max(0) as usize, false, &mut norm_lead)?;
    } else if dst_compact_first {
        let start = norm_lead
            .iter()
            .position(|p| !p.kind().is_horizontal_ws())
            .unwrap_or(norm_lead.len());
        norm_lead.drain(..start);
    }
    if !last_bs && !has_nl(&norm_trail) {
        norm_trail.push(ed.nl(dst_nl)?);
    }
    let cloned = clone_subtree(&mut ed, None, entry_nid, None, &norm_lead, &norm_trail)?;
    shift_yaml_subtree_indent(
        &mut ed,
        cloned,
        delta,
        (dst_col.max(0) as usize) + 1,
        !dst_compact_first,
    )?;
    if src_c == dst_nid {
        apply_hoisted_comment(&mut ed, hoisted.as_ref());
        move_slot_in_parent(&mut ed, src_c, src_idx, insert_idx, ChildId::node(cloned)?);
    } else {
        IndentedBlock::delete_item(&mut ed, src_c, src_idx, policy)?;
        ed.insert_child(dst_nid, insert_idx, ChildId::node(cloned)?);
    }
    if let Some(n) = src_next_compact {
        strip_first_token_indent(&mut ed, n);
    }
    if let Some(p) = dst_prev {
        ensure_node_ends_with_nl(&mut ed, p, dst_nl)?;
    }
    if let Some(of) = dst_old_first {
        prepend_first_token_indent(&mut ed, of, dst_col.max(0) as usize)?;
    }
    ed.commit()?;
    Ok(DeleteOutcome {
        deleted_first_token,
        hoisted,
    })
}

#[allow(clippy::too_many_arguments)]
fn move_flow_to_flow(
    tree: &mut CstTree,
    src_c: NodeId,
    src_idx: usize,
    entry_nid: NodeId,
    dst_nid: NodeId,
    insert_idx: usize,
    policy: CommentPolicy,
    deleted_first_token: Option<TokenId>,
    hoisted: Option<HoistedComment>,
) -> Result<DeleteOutcome, EditError> {
    let skip_comma = DelimitedFlow::item_comma_token(tree, entry_nid);
    let (dst_ml, dst_nl) = (
        is_multiline_interior(tree, dst_nid),
        detect_newline_with_ancestors(tree, dst_nid),
    );
    let dst_col =
        node_base_indent_col(tree, dst_nid) + YamlCstAdapter::detect_indent_step(tree, dst_nid);
    let (mut ed, mut lead, mut trail) = (BatchEditor::new(tree), Vec::new(), Vec::new());
    if dst_ml {
        push_spaces_trivia(&mut ed, dst_col, true, &mut lead)?;
        trail.push(ed.nl(dst_nl)?);
    }
    let cloned = clone_subtree(&mut ed, None, entry_nid, skip_comma, &lead, &trail)?;
    if src_c == dst_nid {
        apply_hoisted_comment(&mut ed, hoisted.as_ref());
        let keep_tr = DelimitedFlow::detect_trailing_comma(ed.tree(), src_c);
        DelimitedFlow::move_item_in_place(
            &mut ed, src_c, src_idx, insert_idx, cloned, dst_ml, keep_tr,
        )?;
    } else {
        DelimitedFlow::delete_item(&mut ed, src_c, src_idx, policy)?;
        DelimitedFlow::insert_item(&mut ed, dst_nid, insert_idx, cloned, true)?;
    }
    ed.commit()?;
    Ok(DeleteOutcome {
        deleted_first_token,
        hoisted,
    })
}

fn is_doc_root_container(tree: &CstTree, nid: NodeId) -> bool {
    tree.is_kind(tree.parent_of(nid), SyntaxKind::YAML_DOCUMENT)
}

fn is_empty_flow_in_block_parent(tree: &CstTree, c_nid: NodeId) -> bool {
    let p = tree.parent_of(c_nid);
    tree.kind_of(p).is_some_and(SyntaxKind::is_entry_or_item)
        && !tree.node_has_flag(p, node_flags::FLOW)
}

pub(super) fn decoded_entry_key<'a>(tree: &'a CstTree, child: ChildId) -> Option<Cow<'a, [u8]>> {
    let kn = entry_key_node(tree, child.as_node()?)?;
    tree.is_kind(kn, SyntaxKind::SCALAR).then_some(())?;
    let (_, tid) = scalar_payload_token(tree, kn)?;
    let raw = tree.token_bytes(tid);
    let style = detect_token_style(tree.token(tid)?, Some(raw)).unwrap_or(YamlScalarStyle::Plain);
    if style == YamlScalarStyle::Plain && !raw.contains(&b'\n') && !raw.contains(&b'\r') {
        return Some(Cow::Borrowed(raw));
    }
    decode_scalar_token(raw, style, 0)
        .ok()
        .map(|d| Cow::Owned(d.bytes))
}

fn find_yaml_entry(tree: &mut CstTree, map_nid: NodeId, key: &str) -> Option<NodeId> {
    let idx = tree.find_child_indexed_cow(
        map_nid,
        IndexKeyKind::DecodedKey,
        key.as_bytes(),
        decoded_entry_key,
    )?;
    tree.children_of(map_nid)[idx].as_node()
}

pub(super) fn resolve_yaml_insert_index(
    tree: &CstTree,
    container: NodeId,
    pos: Position,
) -> Result<usize, EditError> {
    let (kids, items) = (
        tree.children_of(container),
        DelimitedFlow::item_indices(tree, container),
    );
    let (first_slot, end_slot) = if is_delimited_flow_container(tree, container) {
        (
            flow_open_punct_index(tree, container).ok_or(EditError::InvalidTarget)? + 1,
            kids.len().checked_sub(1).ok_or(EditError::InvalidTarget)?,
        )
    } else if is_block_container(tree, container) {
        (
            kids.iter()
                .position(|c| c.as_node().is_some())
                .unwrap_or(kids.len()),
            kids.len(),
        )
    } else {
        return Err(EditError::InvalidTarget);
    };
    resolve_position_in_slots(tree, &items, first_slot, end_slot, pos, |t, a| {
        let (c, idx, _) = resolve_entry_in_container(t, a)?;
        (c == container)
            .then_some(idx)
            .ok_or(EditError::InvalidTarget)
    })
}

pub(super) fn ensure_node_ends_with_nl(
    ed: &mut BatchEditor<'_>,
    nid: NodeId,
    nl: &[u8],
) -> Result<(), EditError> {
    let Some((owner, lt)) = ed.tree().last_token_with_owner(nid) else {
        return Ok(());
    };
    if !ends_with_nl_byte(ed.tree().token_bytes(lt)) && !has_nl(ed.tree().trailing_trivia(lt)) {
        if ed.tree().token_has_flag(lt, token_flags::BLOCK_SCALAR) {
            let raw = ed.tree().token_bytes(lt).to_vec();
            match parse_block_scalar_header(&raw)?.chomp {
                Chomping::Strip => {}
                Chomping::Keep => return Err(EditError::LayoutConflict),
                Chomping::Clip => {
                    let mut patched = Vec::with_capacity(raw.len() + 1);
                    patched.extend_from_slice(&[raw[0], b'-']);
                    patched.extend_from_slice(&raw[1..]);
                    ed.replace_token_bytes_in(owner, lt, patched);
                }
            }
        }
        ensure_trailing_nl(ed, owner, lt, nl, false)?;
    }
    Ok(())
}

fn strip_first_token_indent(ed: &mut BatchEditor<'_>, nid: NodeId) {
    if let Some((owner, ft)) = ed.tree().first_token_with_owner(nid) {
        let lead = ed.tree().leading_trivia(ft);
        let start = lead
            .iter()
            .position(|p| !p.kind().is_horizontal_ws())
            .unwrap_or(lead.len());
        ed.set_lead(owner, ft, lead[start..].to_vec());
    }
}

fn prepend_first_token_indent(
    ed: &mut BatchEditor<'_>,
    nid: NodeId,
    cols: usize,
) -> Result<(), EditError> {
    if let Some((owner, ft)) = ed.tree().first_token_with_owner(nid) {
        let mut lead = Vec::new();
        push_spaces_trivia(ed, cols, false, &mut lead)?;
        lead.extend_from_slice(ed.tree().leading_trivia(ft));
        ed.set_lead(owner, ft, lead);
    }
    Ok(())
}
