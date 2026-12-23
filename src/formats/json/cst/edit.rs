//! JSON / JSONC / JSON5 [`CstEditDriver`] implementation: path lookup, member/item mutations,
//! reorder, move, and comment fact edits.

#![forbid(unsafe_code)]

use alloc::borrow::Cow;
use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use super::build::{
    BuildCtx, ValueBuilder, build_entry_outer_trivia, collect_trivia_bytes, format_key_token,
    format_scalar_spec, import_raw_entry, node_replacement_slot, replace_raw_node,
};
use super::format::{
    append_missing_nl, convert_cst_to_strict_json, format_block_to_flow, format_flow_to_block,
};
use super::{
    JsonCstAdapter, JsonDialect, KeyStyle, container_base_indent, decode_json_string_or_ident,
    entry_value_node, member_key_token, parse_json_cst, project_json_tape, root_value_node,
};
use crate::model::TreeTape;
use crate::model::cst::driver::{
    CstEditDriver, DeleteOutcome, EditStep, FactEdit, FactSelector, InsertSpec, Position, ValueSpec,
};
use crate::model::cst::editor::{BatchEditor, TapeProvenance};
use crate::model::cst::helpers::{
    SingleTokenReplace, apply_hoisted_comment, clone_subtree, compute_hoisted_comment,
    detect_newline_with_ancestors, pre_comma_last_token, push_indent_trivia, replace_single_token,
    resolve_entry_in_container, resolve_position_in_slots, resolve_value_node,
};
use crate::model::cst::layout::{DelimitedFlow, EditError, QuoteStyle};
use crate::model::cst::source::SourceBuf;
use crate::model::cst::tree::{
    ChildId, CstTree, IndexKeyKind, NodeId, TriviaKind, TriviaPiece, node_flags, token_flags,
};
use crate::model::cst::trivia::{
    CommentPolicy, classify_inline_trailing, classify_item_leading, is_multiline_interior,
    leading_indent_bytes,
};
use crate::model::cst::{FormatId, SyntaxKind, TokenKind};
use crate::model::facts::{FactMask, TreeFacts};

impl CstEditDriver for JsonCstAdapter {
    fn parse(&self, src: SourceBuf) -> Result<CstTree, EditError> {
        parse_json_cst(src, self.dialect())
    }

    fn validate_bytes(&self, bytes: &[u8]) -> Result<(), EditError> {
        if self.dialect() == JsonDialect::Json {
            crate::formats::json::validate(bytes).map_err(|_| EditError::InvalidResult)?;
        }
        Ok(())
    }

    fn project_tape<'t>(
        &self,
        tree: &'t CstTree,
    ) -> Result<(TreeTape<'t>, Option<TreeFacts>, Vec<TapeProvenance>), EditError> {
        project_json_tape(tree)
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
        let kind = tree
            .node(cur)
            .ok_or(EditError::InvalidTarget)?
            .syntax_kind();
        match step {
            EditStep::Key(k) if kind == SyntaxKind::OBJECT => {
                let m =
                    find_json_member(tree, cur, k, self.dialect()).ok_or(EditError::NotFound)?;
                entry_value_node(tree, m).ok_or(EditError::InvalidTarget)
            }
            EditStep::Index(i) if kind == SyntaxKind::ARRAY => {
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

    fn set(&self, tree: &mut CstTree, target: ChildId, value: ValueSpec) -> Result<(), EditError> {
        let val_nid = resolve_value_node(tree, target, entry_value_node)?;
        if let ValueSpec::Raw(raw) = value {
            return replace_raw_node(tree, *self, val_nid, &raw);
        }
        if tree
            .node(val_nid)
            .is_some_and(|n| n.syntax_kind() == SyntaxKind::SCALAR)
            && value.is_scalar()
        {
            let tid = tree.first_token(val_nid).ok_or(EditError::InvalidTarget)?;
            let old = *tree.token(tid).ok_or(EditError::InvalidTarget)?;
            let old_bytes = tree.token_bytes(tid).to_vec();
            let (kind, flags, bytes) = format_scalar_spec(
                *self,
                &value,
                Some(&old),
                Some(&old_bytes),
                QuoteStyle::Double,
            )?;
            let mut ed = BatchEditor::new(tree);
            replace_single_token(
                &mut ed,
                SingleTokenReplace {
                    owner: val_nid,
                    slot: 0,
                    tid,
                    old,
                    kind,
                    flags,
                    bytes,
                    trailing_override: None,
                },
            )?;
            ed.commit()?;
            return Ok(());
        }
        let (parent, child_idx, lead, trail) = node_replacement_slot(tree, val_nid)?;
        let ctx = BuildCtx::for_parent(tree, parent, *self);
        let mut ed = BatchEditor::new(tree);
        let new_val = ValueBuilder {
            ed: &mut ed,
            adapter: *self,
            ctx,
            depth: 0,
        }
        .build_value(&value, lead, trail)?;
        ed.replace_subtree(parent, child_idx, ChildId::node(new_val)?);
        ed.commit()?;
        Ok(())
    }

    fn replace_raw(&self, tree: &mut CstTree, target: ChildId, raw: &str) -> Result<(), EditError> {
        replace_raw_node(
            tree,
            *self,
            resolve_value_node(tree, target, entry_value_node)?,
            raw,
        )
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
        let insert_idx = resolve_flow_insert_index(tree, c_nid, pos)?;
        let ctx = BuildCtx::for_container(tree, c_nid, *self);
        let items = DelimitedFlow::item_indices(tree, c_nid);
        let prev_item = items
            .iter()
            .copied()
            .rev()
            .find(|&i| i < insert_idx)
            .and_then(|i| tree.children_of(c_nid)[i].as_node());
        let prev_had_comma =
            prev_item.is_some_and(|p| DelimitedFlow::item_comma_token(tree, p).is_some());

        let mut ed = BatchEditor::new(tree);
        let (mut lead, mut trail) = (Vec::new(), Vec::new());
        if ctx.multiline {
            push_indent_trivia(&mut ed, &ctx.indent, &mut lead)?;
            trail.push(ed.make_synth_trivia(TriviaKind::Newline, ctx.nl)?);
        }
        let new_entry = match (ckind, spec) {
            (SyntaxKind::OBJECT, InsertSpec::Member { key, value }) => ValueBuilder {
                ed: &mut ed,
                adapter: *self,
                ctx: ctx.clone(),
                depth: 0,
            }
            .build_member(&key, &value, lead, trail)?,
            (SyntaxKind::ARRAY, InsertSpec::Item(value)) => {
                let vn = ValueBuilder {
                    ed: &mut ed,
                    adapter: *self,
                    ctx: ctx.clone(),
                    depth: 0,
                }
                .build_value(&value, lead, trail)?;
                ed.alloc_synth_node(SyntaxKind::ITEM, node_flags::FLOW, 0, &[ChildId::node(vn)?])?
            }
            (SyntaxKind::OBJECT, InsertSpec::Raw(raw)) => {
                import_raw_entry(&mut ed, *self, &ctx, true, &raw)?
            }
            (SyntaxKind::ARRAY, InsertSpec::Raw(raw)) => {
                import_raw_entry(&mut ed, *self, &ctx, false, &raw)?
            }
            _ => return Err(EditError::InvalidTarget),
        };

        if ctx.multiline
            && let Some(pn) = prev_item
            && let Some((lo, lt)) = ed.tree().last_token_with_owner(pn)
        {
            append_missing_nl(&mut ed, lo, lt, ctx.nl)?;
        }
        pad_single_line_footer_comment(&mut ed, c_nid, items.is_empty(), ctx.multiline)?;
        DelimitedFlow::insert_item(
            &mut ed,
            c_nid,
            insert_idx,
            new_entry,
            self.dialect().allows_trailing_comma(),
        )?;
        ed.commit()?;
        if !ctx.multiline {
            harmonize_single_line_commas(
                tree,
                c_nid,
                prev_item.filter(|_| !prev_had_comma),
                new_entry,
                &ctx.comma_ws,
            )?;
        }
        Ok(new_entry)
    }

    fn delete(
        &self,
        tree: &mut CstTree,
        target: ChildId,
        policy: CommentPolicy,
    ) -> Result<DeleteOutcome, EditError> {
        let (container, child_idx, entry_nid) = resolve_entry_in_container(tree, target)?;
        let items = DelimitedFlow::item_indices(tree, container);
        let was_last_with_comma = items.last().copied() == Some(child_idx)
            && DelimitedFlow::item_comma_token(tree, entry_nid).is_some();
        let prev_item = items
            .iter()
            .copied()
            .rev()
            .find(|&i| i < child_idx)
            .and_then(|i| tree.children_of(container)[i].as_node());
        let deleted_first_token = tree.first_token(entry_nid);
        let hoisted = compute_hoisted_comment(tree, container, child_idx, entry_nid, policy);

        let mut ed = BatchEditor::new(tree);
        DelimitedFlow::delete_item(&mut ed, container, child_idx, policy)?;
        if was_last_with_comma && !is_multiline_interior(ed.tree(), container) {
            clear_comma_ws(&mut ed, prev_item);
        }
        ed.commit()?;
        Ok(DeleteOutcome {
            deleted_first_token,
            hoisted,
        })
    }

    fn rename(&self, tree: &mut CstTree, target: ChildId, new_key: &str) -> Result<(), EditError> {
        let (_, _, member_nid) = resolve_entry_in_container(tree, target)?;
        if tree
            .node(member_nid)
            .is_none_or(|n| n.syntax_kind() != SyntaxKind::MEMBER)
        {
            return Err(EditError::InvalidTarget);
        }
        let tid = member_key_token(tree, member_nid).ok_or(EditError::InvalidTarget)?;
        let old = *tree.token(tid).ok_or(EditError::InvalidTarget)?;
        let style = if old.token_kind() == TokenKind::IDENT {
            KeyStyle::Unquoted
        } else if old.has_flag(token_flags::SINGLE_QUOTED) {
            KeyStyle::Single
        } else {
            KeyStyle::Double
        };
        let (kind, flags, bytes) = format_key_token(*self, new_key, style);
        let mut ed = BatchEditor::new(tree);
        replace_single_token(
            &mut ed,
            SingleTokenReplace {
                owner: member_nid,
                slot: 0,
                tid,
                old,
                kind,
                flags,
                bytes,
                trailing_override: None,
            },
        )?;
        ed.commit()?;
        Ok(())
    }

    fn reorder(
        &self,
        tree: &mut CstTree,
        container: ChildId,
        new_order: &[usize],
    ) -> Result<(), EditError> {
        let c_nid = container.as_node().ok_or(EditError::InvalidTarget)?;
        if !is_json_container(tree, c_nid) {
            return Err(EditError::InvalidTarget);
        }
        let multiline = is_multiline_interior(tree, c_nid);
        let nl = detect_newline_with_ancestors(tree, c_nid);
        let comma_ws = Self::detect_comma_space(tree, c_nid);
        let close_shared_line = multiline
            && DelimitedFlow::item_indices(tree, c_nid)
                .last()
                .and_then(|&i| tree.children_of(c_nid)[i].as_node())
                .and_then(|it| tree.last_token(it))
                .is_some_and(|lt| {
                    !tree
                        .trailing_trivia(lt)
                        .iter()
                        .any(|p| p.kind() == TriviaKind::Newline)
                });
        let mut ed = BatchEditor::new(tree);
        DelimitedFlow::reorder_items(&mut ed, c_nid, new_order)?;
        ed.commit()?;
        harmonize_container_after_reorder(tree, c_nid, multiline, close_shared_line, nl, &comma_ws)
    }

    fn move_node(
        &self,
        tree: &mut CstTree,
        src: ChildId,
        dst_container: ChildId,
        pos: Position,
        policy: CommentPolicy,
    ) -> Result<DeleteOutcome, EditError> {
        move_json_entry(tree, *self, src, dst_container, pos, policy)
    }

    fn set_fact(
        &self,
        tree: &mut CstTree,
        target: ChildId,
        fact: FactEdit,
    ) -> Result<(), EditError> {
        let (sel, text) = match &fact {
            FactEdit::HeadComment(s) => (FactSelector::HeadComment, s.as_str()),
            FactEdit::InlineComment(s) => (FactSelector::InlineComment, s.as_str()),
            FactEdit::FooterComment(s) => (FactSelector::FooterComment, s.as_str()),
            FactEdit::YamlTag(_)
            | FactEdit::YamlAnchor(_)
            | FactEdit::XmlAttr { .. }
            | FactEdit::XmlNs { .. }
            | FactEdit::XmlPi { .. } => {
                return Err(EditError::UnspellableValue);
            }
        };
        self.validate_comment(text)?;
        mutate_comment_fact(tree, target, sel, Some(text))
    }

    fn delete_fact(
        &self,
        tree: &mut CstTree,
        target: ChildId,
        selector: FactSelector,
    ) -> Result<(), EditError> {
        mutate_comment_fact(tree, target, selector, None)
    }

    fn flow_to_block(
        &self,
        tree: &mut CstTree,
        target: ChildId,
        indent: usize,
        tab: bool,
    ) -> Result<(), EditError> {
        let nid = target.as_node().ok_or(EditError::InvalidTarget)?;
        let step = if tab {
            b"\t".to_vec()
        } else {
            vec![b' '; indent.max(1)]
        };
        let mut ed = BatchEditor::new(tree);
        format_flow_to_block(&mut ed, nid, &step)?;
        ed.commit()?;
        Ok(())
    }

    fn block_to_flow(&self, tree: &mut CstTree, target: ChildId) -> Result<(), EditError> {
        let nid = target.as_node().ok_or(EditError::InvalidTarget)?;
        let mut ed = BatchEditor::new(tree);
        format_block_to_flow(&mut ed, nid)?;
        ed.commit()?;
        Ok(())
    }

    fn reflow_root(&self, tree: &mut CstTree, indent: usize, tab: bool) -> Result<(), EditError> {
        let Some(rv) = root_value_node(tree) else {
            return Ok(());
        };
        self.flow_to_block(tree, ChildId::node(rv)?, indent, tab)
    }

    fn convert_to(
        &self,
        tree: &CstTree,
        target_format: FormatId,
    ) -> Result<(Vec<u8>, FactMask), EditError> {
        match (self.dialect(), target_format) {
            (_, FormatId::Json) => convert_cst_to_strict_json(tree),
            (JsonDialect::Json, FormatId::Jsonc | FormatId::Json5)
            | (JsonDialect::Jsonc, FormatId::Json5) => Ok((tree.render(), FactMask::NONE)),
            _ => Err(EditError::InvalidTarget),
        }
    }
}

#[inline]
fn is_json_container(tree: &CstTree, nid: NodeId) -> bool {
    tree.node(nid)
        .is_some_and(|n| matches!(n.syntax_kind(), SyntaxKind::OBJECT | SyntaxKind::ARRAY))
}

#[inline]
fn has_line_terminator(s: &str) -> bool {
    s.contains(['\n', '\r', '\u{2028}', '\u{2029}'])
}

fn decoded_member_key<'a>(
    tree: &'a CstTree,
    child: ChildId,
    dialect: JsonDialect,
) -> Option<Cow<'a, [u8]>> {
    let nid = child.as_node()?;
    (tree.node(nid)?.syntax_kind() == SyntaxKind::MEMBER).then_some(())?;
    let raw = tree.token_bytes(member_key_token(tree, nid)?);
    if let Some(inner) = raw.strip_prefix(b"\"").and_then(|s| s.strip_suffix(b"\"")) {
        if !inner.contains(&b'\\') {
            return Some(Cow::Borrowed(inner));
        }
    } else if dialect == JsonDialect::Json5 {
        if let Some(inner) = raw.strip_prefix(b"'").and_then(|s| s.strip_suffix(b"'")) {
            if !inner.contains(&b'\\') {
                return Some(Cow::Borrowed(inner));
            }
        } else if !raw.contains(&b'\\') {
            return Some(Cow::Borrowed(raw));
        }
    }
    decode_json_string_or_ident(raw, dialect).map(Cow::Owned)
}

fn find_json_member(
    tree: &mut CstTree,
    obj: NodeId,
    key: &str,
    dialect: JsonDialect,
) -> Option<NodeId> {
    let idx =
        tree.find_child_indexed_cow(obj, IndexKeyKind::DecodedKey, key.as_bytes(), |t, c| {
            decoded_member_key(t, c, dialect)
        })?;
    tree.children_of(obj)[idx].as_node()
}

fn resolve_flow_insert_index(
    tree: &CstTree,
    container: NodeId,
    pos: Position,
) -> Result<usize, EditError> {
    let kids = tree.children_of(container);
    if !is_json_container(tree, container) || kids.len() < 2 {
        return Err(EditError::InvalidTarget);
    }
    let items = DelimitedFlow::item_indices(tree, container);
    resolve_position_in_slots(tree, &items, 1, kids.len() - 1, pos, |t, a| {
        let (c, idx, _) = resolve_entry_in_container(t, a)?;
        if c != container {
            return Err(EditError::InvalidTarget);
        }
        Ok(idx)
    })
}

fn lift_or_node(tree: &CstTree, cid: ChildId) -> Result<NodeId, EditError> {
    resolve_entry_in_container(tree, cid)
        .map(|(_, _, e)| e)
        .or_else(|_| cid.as_node().ok_or(EditError::InvalidTarget))
}

fn make_comment_piece(
    ed: &mut BatchEditor<'_>,
    text: &str,
    block: bool,
) -> Result<TriviaPiece, EditError> {
    if block {
        if text.contains("*/") {
            return Err(EditError::UnspellableValue);
        }
        Ok(ed.make_synth_trivia(TriviaKind::BlockComment, format!("/* {text} */").as_bytes())?)
    } else {
        Ok(ed.make_synth_trivia(TriviaKind::LineComment, format!("// {text}").as_bytes())?)
    }
}

fn mutate_comment_fact(
    tree: &mut CstTree,
    cid: ChildId,
    sel: FactSelector,
    body: Option<&str>,
) -> Result<(), EditError> {
    match sel {
        FactSelector::HeadComment => {
            let nid = lift_or_node(tree, cid)?;
            let (owner, tok) = tree
                .first_token_with_owner(nid)
                .ok_or(EditError::InvalidTarget)?;
            let (nl, ind) = (
                detect_newline_with_ancestors(tree, owner),
                leading_indent_bytes(tree, nid),
            );
            let mut ed = BatchEditor::new(tree);
            let mut lead = Vec::new();
            if let Some(text) = body {
                push_indent_trivia(&mut ed, &ind, &mut lead)?;
                lead.push(make_comment_piece(
                    &mut ed,
                    text,
                    has_line_terminator(text),
                )?);
                lead.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
            }
            push_indent_trivia(&mut ed, &ind, &mut lead)?;
            ed.replace_trivia_in(owner, tok, Some(lead), None);
            ed.commit()?;
        }
        FactSelector::InlineComment => {
            let nid = lift_or_node(tree, cid)?;
            let (owner, tok) = tree
                .last_token_with_owner(nid)
                .ok_or(EditError::InvalidTarget)?;
            let old_tr = tree.trailing_trivia(tok).to_vec();
            let nl_pos = old_tr.iter().position(|p| p.kind() == TriviaKind::Newline);
            let mut ed = BatchEditor::new(tree);
            let tr = if let Some(text) = body {
                let mut v = vec![
                    ed.make_synth_trivia(TriviaKind::Space, b" ")?,
                    make_comment_piece(
                        &mut ed,
                        text,
                        nl_pos.is_none() || has_line_terminator(text),
                    )?,
                ];
                if let Some(p) = nl_pos {
                    v.extend_from_slice(&old_tr[p..]);
                } else {
                    v.extend(old_tr.into_iter().filter(|p| p.kind().is_horizontal_ws()));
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
            let c_nid = cid.as_node().ok_or(EditError::InvalidTarget)?;
            if !tree
                .node(c_nid)
                .is_some_and(|n| n.syntax_kind().is_collection())
            {
                return Err(EditError::InvalidTarget);
            }
            let ct = tree
                .children_of(c_nid)
                .last()
                .and_then(|c| c.as_token())
                .ok_or(EditError::InvalidTarget)?;
            let (ml, nl, c_ind, o_ind) = (
                is_multiline_interior(tree, c_nid),
                detect_newline_with_ancestors(tree, c_nid),
                JsonCstAdapter::detect_child_indent(tree, c_nid),
                container_base_indent(tree, c_nid),
            );
            let mut ed = BatchEditor::new(tree);
            let mut lead = Vec::new();
            if let Some(text) = body {
                if !ml || has_line_terminator(text) {
                    lead.push(ed.make_synth_trivia(TriviaKind::Space, b" ")?);
                    lead.push(make_comment_piece(&mut ed, text, true)?);
                    if ml {
                        lead.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
                        push_indent_trivia(&mut ed, &o_ind, &mut lead)?;
                    }
                } else {
                    push_indent_trivia(&mut ed, &c_ind, &mut lead)?;
                    lead.push(make_comment_piece(&mut ed, text, false)?);
                    lead.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
                    push_indent_trivia(&mut ed, &o_ind, &mut lead)?;
                }
            } else if ml {
                push_indent_trivia(&mut ed, &o_ind, &mut lead)?;
            }
            ed.replace_trivia_in(c_nid, ct, Some(lead), None);
            ed.commit()?;
        }
        FactSelector::YamlTag
        | FactSelector::YamlAnchor
        | FactSelector::XmlAttr(_)
        | FactSelector::XmlNs(_)
        | FactSelector::XmlPi(_) => {
            return Err(EditError::UnspellableValue);
        }
    }
    Ok(())
}

fn pad_single_line_footer_comment(
    ed: &mut BatchEditor<'_>,
    c_nid: NodeId,
    was_empty: bool,
    multiline: bool,
) -> Result<(), EditError> {
    if was_empty
        && !multiline
        && let Some(ct) = ed
            .tree()
            .children_of(c_nid)
            .last()
            .and_then(|c| c.as_token())
    {
        let cl = ed.tree().leading_trivia(ct).to_vec();
        if cl.first().is_some_and(|p| p.kind().is_comment()) {
            let mut spaced = vec![ed.make_synth_trivia(TriviaKind::Space, b" ")?];
            spaced.extend(cl);
            ed.replace_trivia_in(c_nid, ct, Some(spaced), None);
        }
    }
    Ok(())
}

fn clear_comma_ws(ed: &mut BatchEditor<'_>, item: Option<NodeId>) {
    if let Some(it) = item
        && let Some(comma) = DelimitedFlow::item_comma_token(ed.tree(), it)
        && !classify_inline_trailing(ed.tree().trailing_trivia(comma)).has_inline_comment()
    {
        ed.replace_trivia_in(it, comma, None, Some(Vec::new()));
    }
}

fn set_comma_ws(
    ed: &mut BatchEditor<'_>,
    item: NodeId,
    keep_ws: bool,
    comma_ws: &[u8],
) -> Result<bool, EditError> {
    let Some(comma) = DelimitedFlow::item_comma_token(ed.tree(), item) else {
        return Ok(false);
    };
    if classify_inline_trailing(ed.tree().trailing_trivia(comma)).has_inline_comment() {
        return Ok(false);
    }
    let mut tr = Vec::new();
    if keep_ws {
        push_indent_trivia(ed, comma_ws, &mut tr)?;
    }
    ed.replace_trivia_in(item, comma, None, Some(tr));
    Ok(true)
}

fn harmonize_single_line_commas(
    tree: &mut CstTree,
    c_nid: NodeId,
    prev_new_comma: Option<NodeId>,
    new_entry: NodeId,
    comma_ws: &[u8],
) -> Result<(), EditError> {
    let last_item = DelimitedFlow::item_indices(tree, c_nid)
        .last()
        .and_then(|&i| tree.children_of(c_nid)[i].as_node());
    let (mut ed, mut dirty) = (BatchEditor::new(tree), false);
    if let Some(p) = prev_new_comma {
        dirty |= set_comma_ws(&mut ed, p, true, comma_ws)?;
    }
    dirty |= set_comma_ws(&mut ed, new_entry, last_item != Some(new_entry), comma_ws)?;
    if dirty {
        ed.commit()?;
    }
    Ok(())
}

fn harmonize_container_after_reorder(
    tree: &mut CstTree,
    c_nid: NodeId,
    multiline: bool,
    close_shared_line: bool,
    nl: &[u8],
    comma_ws: &[u8],
) -> Result<(), EditError> {
    let item_nids: Vec<NodeId> = DelimitedFlow::item_indices(tree, c_nid)
        .into_iter()
        .filter_map(|i| tree.children_of(c_nid)[i].as_node())
        .collect();
    let (mut ed, mut dirty) = (BatchEditor::new(tree), false);
    for (pos, &item) in item_nids.iter().enumerate() {
        let is_last = pos + 1 == item_nids.len();
        if !multiline {
            dirty |= set_comma_ws(&mut ed, item, !is_last, comma_ws)?;
        } else if !is_last && let Some((lo, lt)) = ed.tree().last_token_with_owner(item) {
            dirty |= append_missing_nl(&mut ed, lo, lt, nl)?;
        }
    }
    if close_shared_line
        && let Some(&last_item) = item_nids.last()
        && let Some(lt) = ed.tree().last_token(last_item)
        && ed
            .tree()
            .trailing_trivia(lt)
            .iter()
            .any(|p| p.kind() == TriviaKind::Newline)
        && let Some(ct) = ed
            .tree()
            .children_of(c_nid)
            .last()
            .and_then(|c| c.as_token())
    {
        let cl = ed.tree().leading_trivia(ct);
        if !cl.is_empty() && cl.iter().all(|p| p.kind().is_horizontal_ws()) {
            let cur: Vec<u8> = cl
                .iter()
                .flat_map(|&p| ed.tree().trivia_bytes(p).iter().copied())
                .collect();
            let own = leading_indent_bytes(ed.tree(), c_nid);
            let base = if !own.is_empty() {
                own
            } else if let Some(parent) = ed.tree().node(c_nid).map(|n| NodeId(n.parent))
                && ed
                    .tree()
                    .node(parent)
                    .is_some_and(|p| p.syntax_kind().is_entry_or_item())
            {
                leading_indent_bytes(ed.tree(), parent)
            } else {
                Vec::new()
            };
            if cur != base {
                let mut want = Vec::new();
                push_indent_trivia(&mut ed, &base, &mut want)?;
                ed.replace_trivia_in(c_nid, ct, Some(want), None);
                dirty = true;
            }
        }
    }
    if dirty {
        ed.commit()?;
    }
    Ok(())
}

fn move_json_entry(
    tree: &mut CstTree,
    adapter: JsonCstAdapter,
    src_cid: ChildId,
    dst_container: ChildId,
    pos: Position,
    policy: CommentPolicy,
) -> Result<DeleteOutcome, EditError> {
    let (src_c, src_idx, entry_nid) = resolve_entry_in_container(tree, src_cid)?;
    let dst_nid = dst_container.as_node().ok_or(EditError::InvalidTarget)?;
    if tree.node(src_c).map(|n| n.syntax_kind()) != tree.node(dst_nid).map(|n| n.syntax_kind()) {
        return Err(EditError::InvalidTarget);
    }
    if tree.is_ancestor_of(entry_nid, dst_nid) {
        return Err(EditError::InvalidTarget);
    }
    let insert_idx = resolve_flow_insert_index(tree, dst_nid, pos)?;
    if src_c == dst_nid && (insert_idx == src_idx || insert_idx == src_idx + 1) {
        return Ok(DeleteOutcome::default());
    }

    let (src_ml, dst_ml) = (
        is_multiline_interior(tree, src_c),
        is_multiline_interior(tree, dst_nid),
    );
    let (dst_nl, dst_ind, dst_comma_ws, allow_tr) = (
        detect_newline_with_ancestors(tree, dst_nid),
        JsonCstAdapter::detect_child_indent(tree, dst_nid),
        JsonCstAdapter::detect_comma_space(tree, dst_nid),
        adapter.dialect().allows_trailing_comma(),
    );
    let deleted_first_token = tree.first_token(entry_nid);
    let hoisted = compute_hoisted_comment(tree, src_c, src_idx, entry_nid, policy);

    let (mut attached_lead, mut inline_trail) = (Vec::new(), Vec::new());
    if let Some(ft) = deleted_first_token {
        let lead = tree.leading_trivia(ft);
        let split = classify_item_leading(lead);
        if split.has_attached_comment {
            collect_trivia_bytes(tree, &lead[split.detached_end..], &mut attached_lead);
        }
    }
    let skip_comma = DelimitedFlow::item_comma_token(tree, entry_nid);
    for tok in [
        pre_comma_last_token(tree, entry_nid, skip_comma),
        skip_comma,
    ]
    .into_iter()
    .flatten()
    {
        let tr = tree.trailing_trivia(tok);
        let split = classify_inline_trailing(tr);
        if split.has_inline_comment() {
            collect_trivia_bytes(tree, &tr[..split.first_newline], &mut inline_trail);
        }
    }
    if !dst_ml
        && attached_lead
            .iter()
            .chain(inline_trail.iter())
            .any(|(k, b)| {
                *k == TriviaKind::LineComment
                    && b.strip_prefix(b"//")
                        .unwrap_or(b)
                        .windows(2)
                        .any(|w| w == b"*/")
            })
    {
        return Err(EditError::LayoutConflict);
    }

    let src_items = DelimitedFlow::item_indices(tree, src_c);
    let src_was_last_with_comma =
        src_items.last().copied() == Some(src_idx) && skip_comma.is_some();
    let src_prev = src_items
        .iter()
        .copied()
        .rev()
        .find(|&i| i < src_idx)
        .and_then(|i| tree.children_of(src_c)[i].as_node());
    let dst_items = DelimitedFlow::item_indices(tree, dst_nid);
    let dst_prev = dst_items
        .iter()
        .copied()
        .rev()
        .find(|&i| i < insert_idx)
        .and_then(|i| tree.children_of(dst_nid)[i].as_node());
    let dst_prev_had_comma =
        dst_prev.is_some_and(|p| DelimitedFlow::item_comma_token(tree, p).is_some());
    let keep_trailing = allow_tr && DelimitedFlow::detect_trailing_comma(tree, dst_nid);

    // Clone subtree directly from the append-only tree and apply delete + insert atomically.
    let mut ed = BatchEditor::new(tree);
    let (lead, trail) = build_entry_outer_trivia(
        &mut ed,
        &attached_lead,
        &inline_trail,
        dst_ml,
        &dst_ind,
        dst_nl,
    )?;
    let cloned = clone_subtree(&mut ed, None, entry_nid, skip_comma, &lead, &trail)?;

    if src_c == dst_nid {
        apply_hoisted_comment(&mut ed, hoisted.as_ref());
        DelimitedFlow::move_item_in_place(
            &mut ed,
            src_c,
            src_idx,
            insert_idx,
            cloned,
            dst_ml,
            keep_trailing,
        )?;
        ed.commit()?;
        harmonize_container_after_reorder(tree, src_c, dst_ml, false, dst_nl, &dst_comma_ws)?;
    } else {
        DelimitedFlow::delete_item(&mut ed, src_c, src_idx, policy)?;
        if src_was_last_with_comma && !src_ml {
            clear_comma_ws(&mut ed, src_prev);
        }
        if dst_ml
            && let Some(pn) = dst_prev
            && let Some((lo, lt)) = ed.tree().last_token_with_owner(pn)
        {
            append_missing_nl(&mut ed, lo, lt, dst_nl)?;
        }
        pad_single_line_footer_comment(&mut ed, dst_nid, dst_items.is_empty(), dst_ml)?;
        DelimitedFlow::insert_item(&mut ed, dst_nid, insert_idx, cloned, allow_tr)?;
        ed.commit()?;
        if !dst_ml {
            harmonize_single_line_commas(
                tree,
                dst_nid,
                dst_prev.filter(|_| !dst_prev_had_comma),
                cloned,
                &dst_comma_ws,
            )?;
        }
    }
    Ok(DeleteOutcome {
        deleted_first_token,
        hoisted,
    })
}
