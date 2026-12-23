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
    next_token_needs_nl, reconcile_prev_sep_trivia, style_from_flags,
};
use super::format::{convert_yaml_to_json, format_block_to_flow, format_flow_to_block};
use super::parse::parse_yaml_cst;
use super::project::{decode_scalar_token, project_yaml_tape};
use super::scalar::{
    Chomping, ScalarFmtCtx, YamlScalarStyle, format_yaml_string_ctx, parse_block_scalar_header,
};
use super::{
    YamlCstAdapter, detect_token_style, entry_colon_token, entry_key_node, entry_value_node,
    extract_same_line_comments, flow_open_punct_index, is_block_container, is_compact_in_seq_item,
    is_delimited_flow_container, is_flow_container, item_dash_token, node_base_indent_col,
    node_decorations, node_tag_token, root_value_node, scalar_payload_token, subtree_has_comments,
};
use crate::model::TreeTape;
use crate::model::cst::driver::{
    CstEditDriver, DeleteOutcome, EditStep, FactEdit, FactSelector, HoistedComment, InsertSpec,
    MutationKind, Position, UnshareEvent, ValueSpec,
};
use crate::model::cst::editor::{BatchEditor, TapeProvenance};
use crate::model::cst::helpers::{
    SingleTokenReplace, apply_hoisted_comment, clone_subtree, compute_hoisted_comment,
    detect_newline_with_ancestors, replace_single_token, resolve_entry_in_container,
    resolve_position_in_slots, resolve_value_node, validate_permutation,
};
use crate::model::cst::layout::{DelimitedFlow, EditError, IndentedBlock};
use crate::model::cst::source::SourceBuf;
use crate::model::cst::tree::{
    ChildId, CstNode, CstTree, IndexKeyKind, NodeId, TokenId, TriviaKind, TriviaPiece, node_flags,
    token_flags,
};
use crate::model::cst::trivia::{CommentPolicy, classify_item_leading, is_multiline_interior};
use crate::model::cst::{FormatId, SyntaxKind, TokenKind};
use crate::model::facts::{FactMask, TreeFacts};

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
        match (
            tree.node(cur)
                .ok_or(EditError::InvalidTarget)?
                .syntax_kind(),
            step,
        ) {
            (SyntaxKind::MAPPING, EditStep::Key(k)) => {
                let en = find_yaml_entry(tree, cur, k).ok_or(EditError::NotFound)?;
                entry_value_node(tree, en).ok_or(EditError::InvalidTarget)
            }
            (SyntaxKind::SEQUENCE, EditStep::Index(i)) => {
                let &ci = DelimitedFlow::item_indices(tree, cur)
                    .get(i)
                    .ok_or(EditError::NotFound)?;
                let item = tree.children_of(cur)[ci]
                    .as_node()
                    .ok_or(EditError::InvalidTarget)?;
                entry_value_node(tree, item).ok_or(EditError::InvalidTarget)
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
        if tree
            .node(cur)
            .is_some_and(|n| n.syntax_kind() == SyntaxKind::YAML_ALIAS)
        {
            let (name, anchor_node) = find_anchor_for_alias(tree, cur)?;
            if !allow_unshare {
                return Err(EditError::AliasUnshare);
            }
            cur = materialize_alias_site(tree, cur, anchor_node)?;
            unshared.push(UnshareEvent {
                anchor: name,
                reason: "unshared alias during path traversal",
            });
        }
        match self.resolve_step(tree, cur, step) {
            Ok(next) => Ok(next),
            Err(EditError::NotFound)
                if matches!(step, EditStep::Key(_))
                    && tree.node(cur).is_some_and(|n| {
                        n.syntax_kind() == SyntaxKind::MAPPING && n.has_flag(node_flags::MERGED_MAP)
                    }) =>
            {
                let EditStep::Key(k) = step else {
                    return Err(EditError::NotFound);
                };
                if let Some((src_entry, anchor_name)) = find_inherited_merge_entry(tree, cur, k) {
                    if !allow_unshare {
                        return Err(EditError::AliasUnshare);
                    }
                    let new_en = materialize_inherited_entry(tree, cur, src_entry)?;
                    unshared.push(UnshareEvent {
                        anchor: anchor_name,
                        reason: "materialized inherited merge key",
                    });
                    entry_value_node(tree, new_en).ok_or(EditError::InvalidTarget)
                } else {
                    Err(EditError::NotFound)
                }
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
            TapeProvenance::Direct(cid) => {
                if !tree.is_child_reachable_from_root(cid) {
                    return Err(EditError::NotFound);
                }
                Ok(cid)
            }
            TapeProvenance::YamlAlias {
                alias_site,
                anchor_node,
            } => {
                if !tree.is_node_reachable_from_root(alias_site)
                    || !tree.is_node_reachable_from_root(anchor_node)
                {
                    return Err(EditError::NotFound);
                }
                if !allow_unshare {
                    return Err(EditError::AliasUnshare);
                }
                let name = anchor_name_of(tree, anchor_node).unwrap_or_default();
                let new_nid = materialize_alias_site(tree, alias_site, anchor_node)?;
                unshared.push(UnshareEvent {
                    anchor: name,
                    reason: "unshared YAML alias target",
                });
                Ok(ChildId::node(new_nid)?)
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
                if !allow_unshare {
                    return Err(EditError::AliasUnshare);
                }
                let anchor_name = enclosing_anchor_name(tree, source_node).unwrap_or_default();
                let new_en = materialize_inherited_entry(tree, target_map, source_node)?;
                unshared.push(UnshareEvent {
                    anchor: anchor_name,
                    reason: "materialized inherited merge key",
                });
                let val = entry_value_node(tree, new_en).ok_or(EditError::InvalidTarget)?;
                Ok(ChildId::node(val)?)
            }
            TapeProvenance::XmlVirtualArray { .. } => Err(EditError::InvalidTarget),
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
        let parent = NodeId(tree.node(val_nid).ok_or(EditError::InvalidTarget)?.parent);
        let child_idx = tree
            .children_of(parent)
            .iter()
            .position(|&c| c == ChildId(val_nid.0))
            .ok_or(EditError::InvalidTarget)?;
        let in_flow = tree
            .node(parent)
            .is_some_and(|n| n.has_flag(node_flags::FLOW));

        let is_mapping_entry = tree.node(parent).is_some_and(|n| {
            matches!(
                n.syntax_kind(),
                SyntaxKind::ENTRY | SyntaxKind::YAML_MERGE_KEY
            )
        });
        let missing_colon = is_mapping_entry && entry_colon_token(tree, parent).is_none();

        // Fast path: scalar -> scalar update preserving anchor/tag/style/trivia.
        if !missing_colon
            && tree
                .node(val_nid)
                .is_some_and(|n| n.syntax_kind() == SyntaxKind::SCALAR)
            && value.is_scalar()
            && let Some((slot, tid)) = scalar_payload_token(tree, val_nid)
        {
            let old = *tree.token(tid).ok_or(EditError::InvalidTarget)?;
            let old_bytes = tree.token_bytes(tid).to_vec();
            let nl = detect_newline_with_ancestors(tree, val_nid);
            let step = Self::detect_indent_step(tree, val_nid);
            let block_ind = node_base_indent_col(tree, val_nid) + step;
            let (kind, flags, bytes) = format_scalar_value(
                &value,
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
            if let Some(tag_tid) = node_tag_token(tree, val_nid) {
                let new_style = style_from_flags(flags, &bytes);
                check_scalar_tag_compat(
                    tree,
                    val_nid,
                    tree.token_bytes(tag_tid),
                    &bytes,
                    new_style,
                    block_ind,
                )?;
            }
            let was_empty = old.token_kind() == TokenKind::NULL && old_bytes.is_empty();
            let (was_bs, now_bs) = (
                old.has_flag(token_flags::BLOCK_SCALAR),
                (flags & token_flags::BLOCK_SCALAR) != 0,
            );
            let next_needs_nl = !in_flow && !now_bs && next_token_needs_nl(tree, parent, child_idx);
            let mut ed = BatchEditor::new(tree);
            let mut leading_override = None;
            let mut trailing_override = None;
            if was_empty {
                if !in_flow && empty_lead_needs_nl(ed.tree(), ed.tree().leading_trivia(tid)) {
                    let mut l = ed.tree().leading_trivia(tid).to_vec();
                    l.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
                    if ed
                        .tree()
                        .node(parent)
                        .is_some_and(|n| n.syntax_kind().is_entry_or_item())
                    {
                        push_spaces_trivia(&mut ed, block_ind, false, &mut l)?;
                    }
                    leading_override = Some(l);
                }
                let mut cur_tr = ed.tree().trailing_trivia(tid).to_vec();
                let mut tr_changed = false;
                let stolen = if slot > 0
                    && let Some(prev_tid) = ed.tree().children_of(val_nid)[slot - 1].as_token()
                {
                    reconcile_prev_sep_trivia(&mut ed, val_nid, prev_tid, !in_flow)?
                } else if slot == 0
                    && let Some(sep) = entry_colon_token(ed.tree(), parent)
                        .or_else(|| item_dash_token(ed.tree(), parent))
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
                    && !cur_tr
                        .iter()
                        .any(|p| p.kind() == TriviaKind::Newline || p.kind().is_comment())
                {
                    cur_tr = prev_tr;
                    tr_changed = true;
                }
                if cur_tr.first().is_some_and(|p| p.kind().is_comment()) {
                    let mut tr = vec![ed.make_synth_trivia(TriviaKind::Space, b" ")?];
                    tr.extend(cur_tr);
                    cur_tr = tr;
                    tr_changed = true;
                }
                if next_needs_nl && !cur_tr.iter().any(|p| p.kind() == TriviaKind::Newline) {
                    cur_tr.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
                    tr_changed = true;
                }
                if tr_changed {
                    trailing_override = Some(cur_tr);
                }
            } else if was_bs && !now_bs && matches!(old_bytes.last(), Some(b'\n' | b'\r')) {
                let mut tr = ed.tree().trailing_trivia(tid).to_vec();
                if !tr.iter().any(|p| p.kind() == TriviaKind::Newline) {
                    tr.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
                    trailing_override = Some(tr);
                }
            } else if !was_bs && now_bs && matches!(bytes.last(), Some(b'\n' | b'\r')) {
                let mut tr = ed.tree().trailing_trivia(tid).to_vec();
                if tr.last().is_some_and(|p| p.kind() == TriviaKind::Newline) {
                    tr.pop();
                    trailing_override = Some(tr);
                }
            }
            if let Some(l) = leading_override {
                let t =
                    trailing_override.unwrap_or_else(|| ed.tree().trailing_trivia(tid).to_vec());
                let repl = ed.alloc_synth_token(kind, flags, &bytes, &l, &t)?;
                ed.replace_subtree(val_nid, slot, ChildId::token(repl)?);
            } else {
                replace_single_token(
                    &mut ed,
                    SingleTokenReplace {
                        owner: val_nid,
                        slot,
                        tid,
                        old,
                        kind,
                        flags,
                        bytes,
                        trailing_override,
                    },
                )?;
            }
            ed.commit()?;
            return Ok(());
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
                && parsed
                    .node(rv)
                    .is_some_and(|n| n.syntax_kind() == SyntaxKind::SCALAR)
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
                let (_, flags, bytes) = format_scalar_value(
                    &value,
                    None,
                    None,
                    ScalarFmtCtx {
                        flow: in_flow,
                        policy: self.quoting_policy(),
                        block_indent: 0,
                        indent_step: 2,
                        nl: b"\n",
                    },
                )?;
                let st = style_from_flags(flags, &bytes);
                check_scalar_tag_compat(tree, val_nid, tag_bytes, &bytes, st, 0)?;
            }
        }
        let is_entry = tree
            .node(parent)
            .is_some_and(|n| n.syntax_kind().is_entry_or_item());
        let replacing_block = !in_flow
            && match &value {
                ValueSpec::Array(a) => !a.is_empty(),
                ValueSpec::Object(o) => !o.is_empty(),
                ValueSpec::Raw(_) => raw_is_block,
                _ => false,
            };
        let mut lead = if is_block_container(tree, val_nid) && !replacing_block && is_entry {
            Vec::new()
        } else {
            tree.first_token(val_nid)
                .map(|t| tree.leading_trivia(t).to_vec())
                .unwrap_or_default()
        };
        let mut trail = tree
            .last_token(val_nid)
            .map(|t| tree.trailing_trivia(t).to_vec())
            .unwrap_or_default();
        if trail.is_empty()
            && is_empty_null_scalar(tree, val_nid)
            && let Some(&last_dec) = decorations.last()
        {
            trail = tree.trailing_trivia(last_dec).to_vec();
        }
        let last_bs = tree
            .last_token(val_nid)
            .is_some_and(|t| matches!(tree.token_bytes(t).last(), Some(b'\n' | b'\r')));
        let next_needs_nl =
            !in_flow && !replacing_block && next_token_needs_nl(tree, parent, child_idx);
        let ctx = YamlBuildCtx::for_value_slot(tree, parent, *self);

        let mut ed = BatchEditor::new(tree);
        if !in_flow && empty_lead_needs_nl(ed.tree(), &lead) {
            lead.push(ed.make_synth_trivia(TriviaKind::Newline, ctx.nl)?);
            if is_entry {
                push_spaces_trivia(&mut ed, ctx.indent_col + ctx.indent_step, false, &mut lead)?;
            }
        }
        if (last_bs || next_needs_nl) && !trail.iter().any(|p| p.kind() == TriviaKind::Newline) {
            trail.push(ed.make_synth_trivia(TriviaKind::Newline, ctx.nl)?);
        }
        if trail.first().is_some_and(|p| p.kind().is_comment()) {
            trail.insert(0, ed.make_synth_trivia(TriviaKind::Space, b" ")?);
        }
        if is_entry
            && let Some(sep) =
                entry_colon_token(ed.tree(), parent).or_else(|| item_dash_token(ed.tree(), parent))
        {
            if replacing_block && decorations.is_empty() {
                let mut tr = ed.tree().trailing_trivia(sep).to_vec();
                while tr.last().is_some_and(|p| p.kind().is_horizontal_ws()) {
                    tr.pop();
                }
                if !tr.iter().any(|p| p.kind() == TriviaKind::Newline) {
                    tr.push(ed.make_synth_trivia(TriviaKind::Newline, ctx.nl)?);
                }
                ed.replace_trivia_in(parent, sep, None, Some(tr));
            } else if !replacing_block
                && let Some(old_tr) = reconcile_prev_sep_trivia(&mut ed, parent, sep, true)?
            {
                if let Some(np) = old_tr.iter().position(|p| p.kind() == TriviaKind::Newline) {
                    if old_tr[..np].iter().any(|p| p.kind().is_comment()) {
                        trail = old_tr[..np].to_vec();
                        trail.push(ed.make_synth_trivia(TriviaKind::Newline, ctx.nl)?);
                    }
                } else if trail.is_empty() {
                    trail = old_tr;
                }
            }
        } else if let Some(dm) = doc_start_marker(ed.tree(), parent, child_idx) {
            ensure_doc_marker_sep(&mut ed, parent, dm, replacing_block, ctx.nl)?;
        }
        let mut synth_colon = None;
        if missing_colon {
            if in_flow {
                let mut c_lead = Vec::new();
                if let Some(key_nid) = entry_key_node(ed.tree(), parent) {
                    let needs_sp = ed
                        .tree()
                        .children_of(key_nid)
                        .iter()
                        .rev()
                        .find_map(|c| {
                            let tid = c.as_token()?;
                            (!ed.tree().token_bytes(tid).is_empty()).then_some(tid)
                        })
                        .is_some_and(|tid| {
                            ed.tree().token(tid).is_some_and(|t| {
                                matches!(
                                    t.token_kind(),
                                    TokenKind::ANCHOR | TokenKind::TAG | TokenKind::ALIAS
                                )
                            }) && !ed.tree().trailing_trivia(tid).iter().any(|p| {
                                p.kind().is_horizontal_ws() || p.kind() == TriviaKind::Newline
                            })
                        });
                    if needs_sp {
                        c_lead.push(ed.make_synth_trivia(TriviaKind::Space, b" ")?);
                    }
                }
                let sp = ed.make_synth_trivia(TriviaKind::Space, b" ")?;
                synth_colon =
                    Some(ed.alloc_synth_token(TokenKind::PUNCT, 0, b":", &c_lead, &[sp])?);
            } else {
                if let Some(key_nid) = entry_key_node(ed.tree(), parent) {
                    ensure_node_ends_with_nl(&mut ed, key_nid, ctx.nl)?;
                }
                let mut c_lead = Vec::new();
                push_spaces_trivia(&mut ed, ctx.indent_col, false, &mut c_lead)?;
                let c_tr = if replacing_block && decorations.is_empty() {
                    vec![ed.make_synth_trivia(TriviaKind::Newline, ctx.nl)?]
                } else {
                    vec![ed.make_synth_trivia(TriviaKind::Space, b" ")?]
                };
                synth_colon =
                    Some(ed.alloc_synth_token(TokenKind::PUNCT, 0, b":", &c_lead, &c_tr)?);
            }
        }
        let build_ctx = if replacing_block && is_entry {
            ctx.child_block()
        } else {
            ctx
        };
        let mut builder = YamlValueBuilder {
            ed: &mut ed,
            adapter: *self,
            ctx: build_ctx,
            depth: 0,
        };
        let new_val = if let Some(parsed) = parsed_raw {
            builder.build_parsed_raw(&parsed, decorations, lead, trail)?
        } else {
            builder.build_value(&value, decorations, lead, trail)?
        };
        if let Some(colon_tid) = synth_colon {
            ed.splice_children(
                parent,
                child_idx..child_idx + 1,
                vec![ChildId::token(colon_tid)?, ChildId::node(new_val)?],
            );
        } else {
            ed.replace_subtree(parent, child_idx, ChildId::node(new_val)?);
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
        let ckind = tree
            .node(c_nid)
            .ok_or(EditError::InvalidTarget)?
            .syntax_kind();
        if !matches!(ckind, SyntaxKind::MAPPING | SyntaxKind::SEQUENCE) {
            return Err(EditError::InvalidTarget);
        }
        if is_delimited_flow_container(tree, c_nid) {
            if DelimitedFlow::item_indices(tree, c_nid).is_empty()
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
            let ckind = tree
                .node(container)
                .ok_or(EditError::InvalidTarget)?
                .syntax_kind();
            let (open, close) = if ckind == SyntaxKind::MAPPING {
                (b"{", b"}")
            } else {
                (b"[", b"]")
            };
            let nl = detect_newline_with_ancestors(tree, container);
            let mut ed = BatchEditor::new(tree);
            apply_hoisted_comment(&mut ed, hoisted.as_ref());
            let ob = ed.alloc_synth_token(TokenKind::PUNCT, 0, open, &[], &[])?;
            let nl_p = ed.make_synth_trivia(TriviaKind::Newline, nl)?;
            let cb = ed.alloc_synth_token(TokenKind::PUNCT, 0, close, &[], &[nl_p])?;
            ed.splice_children(
                container,
                child_idx..child_idx + 1,
                vec![ChildId::token(ob)?, ChildId::token(cb)?],
            );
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
        let ek = tree
            .node(entry_nid)
            .ok_or(EditError::InvalidTarget)?
            .syntax_kind();
        if !matches!(ek, SyntaxKind::ENTRY | SyntaxKind::YAML_MERGE_KEY) {
            return Err(EditError::InvalidTarget);
        }
        let key_nid = entry_key_node(tree, entry_nid).ok_or(EditError::InvalidTarget)?;
        if tree
            .node(key_nid)
            .is_none_or(|n| n.syntax_kind() != SyntaxKind::SCALAR)
        {
            return Err(EditError::InvalidTarget);
        }
        let (slot, tid) = scalar_payload_token(tree, key_nid).ok_or(EditError::InvalidTarget)?;
        let old = *tree.token(tid).ok_or(EditError::InvalidTarget)?;
        let in_flow = tree
            .node(entry_nid)
            .is_some_and(|n| n.has_flag(node_flags::FLOW));
        let (kind, flags, bytes) = format_yaml_string_ctx(
            new_key,
            detect_token_style(&old, Some(tree.token_bytes(tid))),
            true,
            ScalarFmtCtx {
                flow: in_flow,
                policy: self.quoting_policy(),
                block_indent: 0,
                indent_step: 2,
                nl: b"\n",
            },
        );
        if let Some(tag_tid) = node_tag_token(tree, key_nid) {
            let new_style = style_from_flags(flags, &bytes);
            check_scalar_tag_compat(
                tree,
                key_nid,
                tree.token_bytes(tag_tid),
                &bytes,
                new_style,
                0,
            )?;
        }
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
                        ed.tree()
                            .token(t)
                            .is_some_and(|tok| tok.token_kind() == TokenKind::PUNCT)
                            && ed.tree().token_bytes(t) == b"?"
                    })
            {
                trailing_override = reconcile_prev_sep_trivia(&mut ed, entry_nid, qt, true)?;
            }
        } else if old.has_flag(token_flags::BLOCK_SCALAR)
            && matches!(ed.tree().token_bytes(tid).last(), Some(b'\n' | b'\r'))
        {
            let mut tr = ed.tree().trailing_trivia(tid).to_vec();
            if !tr.iter().any(|p| p.kind() == TriviaKind::Newline) {
                let nl = detect_newline_with_ancestors(ed.tree(), key_nid);
                tr.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
                trailing_override = Some(tr);
            }
        }
        replace_single_token(
            &mut ed,
            SingleTokenReplace {
                owner: key_nid,
                slot,
                tid,
                old,
                kind,
                flags,
                bytes,
                trailing_override,
            },
        )?;
        if ek == SyntaxKind::YAML_MERGE_KEY {
            let fl = ed.tree().node(entry_nid).map_or(0, |n| n.flags);
            ed.set_node_kind_flags(entry_nid, SyntaxKind::ENTRY, fl);
        }
        ed.commit()?;
        guard_yaml_root_bom(tree)?;
        Ok(())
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
        let mut reordered = Vec::with_capacity(items.len());
        for &ord in new_order {
            reordered.push(
                tree.children_of(c_nid)[items[ord]]
                    .as_node()
                    .ok_or(EditError::InvalidTarget)?,
            );
        }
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
        let mut new_kids = ed.tree().children_of(c_nid).to_vec();
        for (slot, &orig) in items.iter().enumerate() {
            new_kids[orig] = ChildId::node(reordered[slot])?;
        }
        ed.splice_children(c_nid, 0..new_kids.len(), new_kids);
        ed.commit()?;
        guard_yaml_root_bom(tree)?;
        Ok(())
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
            FactEdit::HeadComment(s) => {
                Self::validate_comment_body(&s)?;
                mutate_yaml_comment(tree, target, FactSelector::HeadComment, Some(&s))
            }
            FactEdit::InlineComment(s) => {
                Self::validate_comment_body(&s)?;
                if s.contains(['\n', '\r']) {
                    return Err(EditError::UnspellableValue);
                }
                mutate_yaml_comment(tree, target, FactSelector::InlineComment, Some(&s))
            }
            FactEdit::FooterComment(s) => {
                Self::validate_comment_body(&s)?;
                mutate_yaml_comment(tree, target, FactSelector::FooterComment, Some(&s))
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
            FactEdit::XmlAttr { .. } | FactEdit::XmlNs { .. } | FactEdit::XmlPi { .. } => {
                Err(EditError::UnspellableValue)
            }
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
                mutate_yaml_decoration(tree, target, TokenKind::ANCHOR, None)?;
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

    fn convert_to(
        &self,
        tree: &CstTree,
        target_format: FormatId,
    ) -> Result<(Vec<u8>, FactMask), EditError> {
        match target_format {
            FormatId::Json | FormatId::Jsonc | FormatId::Json5 => convert_yaml_to_json(tree),
            _ => Err(EditError::InvalidTarget),
        }
    }
}

impl YamlCstAdapter {
    fn build_insert_entry(
        &self,
        ed: &mut BatchEditor<'_>,
        ctx: &YamlBuildCtx,
        ckind: SyntaxKind,
        spec: InsertSpec,
        lead: Vec<TriviaPiece>,
        trail: Vec<TriviaPiece>,
    ) -> Result<NodeId, EditError> {
        match (ckind, spec) {
            (SyntaxKind::MAPPING, InsertSpec::Member { key, value }) if ctx.flow => {
                YamlValueBuilder {
                    ed,
                    adapter: *self,
                    ctx: ctx.clone(),
                    depth: 0,
                }
                .build_flow_entry(&key, &value, lead, trail)
            }
            (SyntaxKind::MAPPING, InsertSpec::Member { key, value }) => YamlValueBuilder {
                ed,
                adapter: *self,
                ctx: ctx.clone(),
                depth: 0,
            }
            .build_block_entry(&key, &value, lead, trail),
            (SyntaxKind::SEQUENCE, InsertSpec::Item(value)) if ctx.flow => {
                let vn = YamlValueBuilder {
                    ed,
                    adapter: *self,
                    ctx: ctx.clone(),
                    depth: 0,
                }
                .build_value(&value, Vec::new(), lead, trail)?;
                Ok(ed.alloc_synth_node(
                    SyntaxKind::ITEM,
                    node_flags::FLOW,
                    0,
                    &[ChildId::node(vn)?],
                )?)
            }
            (SyntaxKind::SEQUENCE, InsertSpec::Item(value)) => YamlValueBuilder {
                ed,
                adapter: *self,
                ctx: ctx.clone(),
                depth: 0,
            }
            .build_block_item(&value, lead, trail),
            (SyntaxKind::MAPPING, InsertSpec::Raw(raw)) => {
                import_raw_yaml_entry(ed, *self, ctx, true, &raw)
            }
            (SyntaxKind::SEQUENCE, InsertSpec::Raw(raw)) => {
                import_raw_yaml_entry(ed, *self, ctx, false, &raw)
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
        let mut ed = BatchEditor::new(tree);
        let (mut lead, mut trail) = (Vec::new(), Vec::new());
        if ctx.multiline_flow {
            push_spaces_trivia(&mut ed, ctx.indent_col + ctx.indent_step, true, &mut lead)?;
            trail.push(ed.make_synth_trivia(TriviaKind::Newline, ctx.nl)?);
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
        let parent = NodeId(tree.node(c_nid).ok_or(EditError::InvalidTarget)?.parent);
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
        if let Some(sep) =
            entry_colon_token(ed.tree(), parent).or_else(|| item_dash_token(ed.tree(), parent))
        {
            let tr = if decs.is_empty() {
                let mut v = tail_comment.clone();
                v.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
                v
            } else {
                vec![ed.make_synth_trivia(TriviaKind::Space, b" ")?]
            };
            ed.replace_trivia_in(parent, sep, None, Some(tr));
        }
        let mut last_dec_tr = tail_comment;
        last_dec_tr.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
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
            CstNode::pack_yaml_meta(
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
        let prev = items
            .iter()
            .copied()
            .rev()
            .find(|&i| i < insert_idx)
            .and_then(|i| tree.children_of(c_nid)[i].as_node());
        let is_raw = matches!(spec, InsertSpec::Raw(_));

        let mut ed = BatchEditor::new(tree);
        let mut lead = Vec::new();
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
        ed.splice_children(c_nid, insert_idx..insert_idx, vec![ChildId::node(new_en)?]);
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
        if tree.node(src_c).map(|n| n.syntax_kind()) != tree.node(dst_nid).map(|n| n.syntax_kind())
        {
            return Err(EditError::InvalidTarget);
        }
        if tree.is_ancestor_of(entry_nid, dst_nid) {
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
        let mv = MovePlan {
            src_c,
            src_idx,
            entry_nid,
            dst_nid,
            insert_idx,
            policy,
            deleted_first_token: tree.first_token(entry_nid),
            hoisted: compute_hoisted_comment(tree, src_c, src_idx, entry_nid, policy),
        };
        if src_block && dst_block {
            move_block_to_block(tree, mv)
        } else if !src_block && !dst_block {
            move_flow_to_flow(tree, mv)
        } else {
            Err(EditError::LayoutConflict)
        }
    }
}

struct MovePlan {
    src_c: NodeId,
    src_idx: usize,
    entry_nid: NodeId,
    dst_nid: NodeId,
    insert_idx: usize,
    policy: CommentPolicy,
    deleted_first_token: Option<TokenId>,
    hoisted: Option<HoistedComment>,
}

fn move_block_to_block(tree: &mut CstTree, mv: MovePlan) -> Result<DeleteOutcome, EditError> {
    let src_col = IndentedBlock::detect_indent_info(tree, mv.src_c).indent_col as isize;
    let dst_col = IndentedBlock::detect_indent_info(tree, mv.dst_nid).indent_col as isize;
    let (delta, dst_nl) = (
        dst_col - src_col,
        detect_newline_with_ancestors(tree, mv.dst_nid),
    );
    let (src_items, dst_items) = (
        DelimitedFlow::item_indices(tree, mv.src_c),
        DelimitedFlow::item_indices(tree, mv.dst_nid),
    );
    let src_compact_first =
        is_compact_in_seq_item(tree, mv.src_c) && src_items.first().copied() == Some(mv.src_idx);
    let src_next_compact = src_compact_first
        .then(|| {
            src_items
                .get(1)
                .and_then(|&i| tree.children_of(mv.src_c)[i].as_node())
        })
        .flatten();
    let dst_compact_first = is_compact_in_seq_item(tree, mv.dst_nid)
        && dst_items.first().is_some_and(|&f| mv.insert_idx <= f);
    let dst_old_first = dst_compact_first
        .then(|| {
            dst_items
                .first()
                .and_then(|&i| tree.children_of(mv.dst_nid)[i].as_node())
        })
        .flatten();
    let dst_prev = dst_items
        .iter()
        .copied()
        .rev()
        .find(|&i| i < mv.insert_idx && (mv.src_c != mv.dst_nid || i != mv.src_idx))
        .and_then(|i| tree.children_of(mv.dst_nid)[i].as_node());

    let mut norm_lead = mv
        .deleted_first_token
        .map(|ft| {
            let full = tree.leading_trivia(ft);
            full[classify_item_leading(full).detached_end..].to_vec()
        })
        .unwrap_or_default();
    let mut norm_trail = tree
        .last_token(mv.entry_nid)
        .map(|t| tree.trailing_trivia(t).to_vec())
        .unwrap_or_default();
    let last_bs = tree
        .last_token(mv.entry_nid)
        .is_some_and(|t| matches!(tree.token_bytes(t).last(), Some(b'\n' | b'\r')));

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
    if !last_bs && !norm_trail.iter().any(|p| p.kind() == TriviaKind::Newline) {
        norm_trail.push(ed.make_synth_trivia(TriviaKind::Newline, dst_nl)?);
    }
    let cloned = clone_subtree(&mut ed, None, mv.entry_nid, None, &norm_lead, &norm_trail)?;
    let min_flow = (dst_col.max(0) as usize) + 1;
    shift_yaml_subtree_indent(&mut ed, cloned, delta, min_flow, !dst_compact_first)?;
    if mv.src_c == mv.dst_nid {
        apply_hoisted_comment(&mut ed, mv.hoisted.as_ref());
        if let Some(n) = src_next_compact {
            strip_first_token_indent(&mut ed, n);
        }
        if let Some(of) = dst_old_first {
            prepend_first_token_indent(&mut ed, of, dst_col.max(0) as usize)?;
        }
        let orig = ed.tree().children_of(mv.src_c).to_vec();
        let mut kids = orig.clone();
        kids.remove(mv.src_idx);
        kids.insert(
            mv.insert_idx - usize::from(mv.src_idx < mv.insert_idx),
            ChildId::node(cloned)?,
        );
        if let Some(p) = dst_prev {
            ensure_node_ends_with_nl(&mut ed, p, dst_nl)?;
        }
        ed.splice_children(mv.src_c, 0..orig.len(), kids);
    } else {
        IndentedBlock::delete_item(&mut ed, mv.src_c, mv.src_idx, mv.policy)?;
        if let Some(n) = src_next_compact {
            strip_first_token_indent(&mut ed, n);
        }
        if let Some(p) = dst_prev {
            ensure_node_ends_with_nl(&mut ed, p, dst_nl)?;
        }
        if let Some(of) = dst_old_first {
            prepend_first_token_indent(&mut ed, of, dst_col.max(0) as usize)?;
        }
        ed.splice_children(
            mv.dst_nid,
            mv.insert_idx..mv.insert_idx,
            vec![ChildId::node(cloned)?],
        );
    }
    ed.commit()?;
    Ok(DeleteOutcome {
        deleted_first_token: mv.deleted_first_token,
        hoisted: mv.hoisted,
    })
}

fn move_flow_to_flow(tree: &mut CstTree, mv: MovePlan) -> Result<DeleteOutcome, EditError> {
    let skip_comma = DelimitedFlow::item_comma_token(tree, mv.entry_nid);
    let (dst_ml, dst_nl) = (
        is_multiline_interior(tree, mv.dst_nid),
        detect_newline_with_ancestors(tree, mv.dst_nid),
    );
    let dst_col = node_base_indent_col(tree, mv.dst_nid)
        + YamlCstAdapter::detect_indent_step(tree, mv.dst_nid);
    let mut ed = BatchEditor::new(tree);
    let (mut lead, mut trail) = (Vec::new(), Vec::new());
    if dst_ml {
        push_spaces_trivia(&mut ed, dst_col, true, &mut lead)?;
        trail.push(ed.make_synth_trivia(TriviaKind::Newline, dst_nl)?);
    }
    let cloned = clone_subtree(&mut ed, None, mv.entry_nid, skip_comma, &lead, &trail)?;
    if mv.src_c == mv.dst_nid {
        apply_hoisted_comment(&mut ed, mv.hoisted.as_ref());
        let keep_tr = DelimitedFlow::detect_trailing_comma(ed.tree(), mv.src_c);
        DelimitedFlow::move_item_in_place(
            &mut ed,
            mv.src_c,
            mv.src_idx,
            mv.insert_idx,
            cloned,
            dst_ml,
            keep_tr,
        )?;
    } else {
        DelimitedFlow::delete_item(&mut ed, mv.src_c, mv.src_idx, mv.policy)?;
        DelimitedFlow::insert_item(&mut ed, mv.dst_nid, mv.insert_idx, cloned, true)?;
    }
    ed.commit()?;
    Ok(DeleteOutcome {
        deleted_first_token: mv.deleted_first_token,
        hoisted: mv.hoisted,
    })
}

// ---------------------------------------------------------------------------
// Key lookup, positioning, and indentation helpers
// ---------------------------------------------------------------------------

fn is_doc_root_container(tree: &CstTree, nid: NodeId) -> bool {
    tree.node(nid)
        .and_then(|n| tree.node(NodeId(n.parent)))
        .is_some_and(|p| p.syntax_kind() == SyntaxKind::YAML_DOCUMENT)
}

fn is_empty_flow_in_block_parent(tree: &CstTree, c_nid: NodeId) -> bool {
    tree.node(c_nid)
        .and_then(|n| tree.node(NodeId(n.parent)))
        .is_some_and(|p| p.syntax_kind().is_entry_or_item() && !p.has_flag(node_flags::FLOW))
}

pub(super) fn decoded_entry_key<'a>(tree: &'a CstTree, child: ChildId) -> Option<Cow<'a, [u8]>> {
    let kn = entry_key_node(tree, child.as_node()?)?;
    (tree.node(kn)?.syntax_kind() == SyntaxKind::SCALAR).then_some(())?;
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
        if c != container {
            return Err(EditError::InvalidTarget);
        }
        Ok(idx)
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
    if !matches!(ed.tree().token_bytes(lt).last(), Some(b'\n' | b'\r'))
        && !ed
            .tree()
            .trailing_trivia(lt)
            .iter()
            .any(|p| p.kind() == TriviaKind::Newline)
    {
        if ed
            .tree()
            .token(lt)
            .is_some_and(|t| t.has_flag(token_flags::BLOCK_SCALAR))
        {
            let raw = ed.tree().token_bytes(lt).to_vec();
            let hdr = parse_block_scalar_header(&raw)?;
            match hdr.chomp {
                Chomping::Strip => {}
                Chomping::Keep => return Err(EditError::LayoutConflict),
                Chomping::Clip => {
                    let mut patched = Vec::with_capacity(raw.len() + 1);
                    patched.push(raw[0]);
                    patched.push(b'-');
                    patched.extend_from_slice(&raw[1..]);
                    ed.replace_token_bytes_in(owner, lt, patched);
                }
            }
        }
        let mut tr = ed.tree().trailing_trivia(lt).to_vec();
        tr.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
        ed.replace_trivia_in(owner, lt, None, Some(tr));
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
        ed.replace_trivia_in(owner, ft, Some(lead[start..].to_vec()), None);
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
        ed.replace_trivia_in(owner, ft, Some(lead), None);
    }
    Ok(())
}
