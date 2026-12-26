//! JSON / JSONC / JSON5 [`CstEditDriver`] implementation: path lookup, member/item mutations,
//! reorder, move, and comment fact edits.

#![forbid(unsafe_code)]

use alloc::borrow::Cow;
use alloc::{vec, vec::Vec};

use super::build::{
    BuildCtx, ValueBuilder, build_entry_outer_trivia, collect_trivia_bytes, format_key_token,
    format_scalar_spec, import_raw_entry, replace_raw_node,
};
use super::format::{format_block_to_flow, format_flow_to_block, is_unblockable_lc};
use super::{
    JsonCstAdapter, JsonDialect, container_base_indent, decode_json_string_or_ident,
    entry_value_node, member_key_token, parse_json_cst, project_json_tape, root_value_node,
    token_key_style,
};
use crate::model::TreeTape;
use crate::model::cst::SyntaxKind as SK;
use crate::model::cst::driver::{
    CstEditDriver, DeleteOutcome, EditStep, FactEdit, FactSelector as FS, InsertSpec as IS,
    Position, ValueSpec,
};
use crate::model::cst::editor::{BatchEditor, TapeProvenance};
use crate::model::cst::helpers::{
    apply_hoisted_comment, clone_subtree, compute_hoisted_comment, detect_newline_with_ancestors,
    ensure_trailing_nl, has_nl, make_indent_step, node_outer_trivia, node_parent_and_slot,
    pre_comma_last_token, push_indent_trivia, replace_single_token, resolve_entry_in_container,
    resolve_position_in_slots, resolve_value_node, validate_comment_ctrl,
};
use crate::model::cst::layout::{DelimitedFlow as DF, EditError as EE, QuoteStyle};
use crate::model::cst::source::SourceBuf;
use crate::model::cst::tree::{ChildId, CstTree, IndexKeyKind, NodeId, node_flags as NF};
use crate::model::cst::trivia::{
    CommentEditor, CommentPolicy, CommentStyle, classify_inline_trailing, classify_item_leading,
    is_multiline_interior, leading_indent_bytes,
};
use crate::model::facts::TreeFacts;

macro_rules! driver_delegates {
    ($(fn $name:ident $(<$lt:lifetime>)? (&$s:ident $(, $a:ident : $t:ty)*) -> $r:ty = $b:expr;)*) => {$(
        fn $name $(<$lt>)? (&$s $(, $a: $t)*) -> $r { $b }
    )*};
}

impl CstEditDriver for JsonCstAdapter {
    driver_delegates!(
        fn parse(&self, src: SourceBuf) -> Result<CstTree, EE> = parse_json_cst(src, self.dialect());
        fn validate_bytes(&self, bytes: &[u8]) -> Result<(), EE> = match self.dialect() {
            JsonDialect::Json => crate::formats::json::validate(bytes).map_err(|_| EE::InvalidResult),
            d => {
                let tree = parse_json_cst(SourceBuf::from_utf8(bytes.to_vec()).map_err(|_| EE::InvalidResult)?, d).map_err(|_| EE::InvalidResult)?;
                project_json_tape(&tree).map(|_| ()).map_err(|_| EE::InvalidResult)
            }
        };
        fn project_tape<'t>(&self, tree: &'t CstTree) -> Result<(TreeTape<'t>, Option<TreeFacts>, Vec<TapeProvenance>), EE> = project_json_tape(tree);
        fn root_value_node(&self, tree: &CstTree) -> Option<NodeId> = root_value_node(tree);
        fn replace_raw(&self, tree: &mut CstTree, target: ChildId, raw: &str) -> Result<(), EE> = replace_raw_node(tree, *self, resolve_value_node(tree, target, entry_value_node)?, raw);
        fn move_node(&self, tree: &mut CstTree, src: ChildId, dst_container: ChildId, pos: Position, policy: CommentPolicy) -> Result<DeleteOutcome, EE> = move_json_entry(tree, *self, src, dst_container, pos, policy);
        fn delete_fact(&self, tree: &mut CstTree, target: ChildId, selector: FS) -> Result<(), EE> = mutate_comment_fact(tree, target, selector, None);
        fn flow_to_block(&self, tree: &mut CstTree, target: ChildId, indent: usize, tab: bool) -> Result<(), EE> = { let nid = target.as_node().ok_or(EE::InvalidTarget)?; let step = make_indent_step(indent, tab); BatchEditor::run(tree, |ed| format_flow_to_block(ed, nid, &step)) };
        fn block_to_flow(&self, tree: &mut CstTree, target: ChildId) -> Result<(), EE> = { let nid = target.as_node().ok_or(EE::InvalidTarget)?; BatchEditor::run(tree, |ed| format_block_to_flow(ed, nid)) };
        fn reflow_root(&self, tree: &mut CstTree, indent: usize, tab: bool) -> Result<(), EE> = match root_value_node(tree) { Some(rv) => self.flow_to_block(tree, ChildId::node(rv)?, indent, tab), None => Ok(()) };
        fn extract_subtree_doc(&self, tree: &CstTree, nid: NodeId, _last: Option<EditStep<'_>>) -> Option<(Vec<u8>, bool)> = matches!(tree.kind_of(nid), Some(SK::SCALAR | SK::OBJECT | SK::ARRAY)).then(|| { let mut buf = Vec::new(); tree.render_subtree_into(nid, &mut buf); (buf, false) });
    );

    fn resolve_step(
        &self,
        tree: &mut CstTree,
        cur: NodeId,
        step: EditStep<'_>,
    ) -> Result<NodeId, EE> {
        let entry = match (tree.kind_of(cur).ok_or(EE::InvalidTarget)?, step) {
            (SK::OBJECT, EditStep::Key(k)) => {
                find_json_member(tree, cur, k, self.dialect()).ok_or(EE::NotFound)?
            }
            (SK::ARRAY, EditStep::Index(i)) => {
                let ci = DF::nth_item_index(tree, cur, i).ok_or(EE::NotFound)?;
                tree.child_node(cur, ci).ok_or(EE::InvalidTarget)?
            }
            _ => return Err(EE::NotFound),
        };
        entry_value_node(tree, entry).ok_or(EE::InvalidTarget)
    }

    fn set(&self, tree: &mut CstTree, target: ChildId, value: ValueSpec) -> Result<(), EE> {
        let val_nid = resolve_value_node(tree, target, entry_value_node)?;
        if let ValueSpec::Raw(raw) = value {
            return replace_raw_node(tree, *self, val_nid, &raw);
        }
        if tree.is_kind(val_nid, SK::SCALAR) && value.is_scalar() {
            let tid = tree.first_token(val_nid).ok_or(EE::InvalidTarget)?;
            let old = *tree.token(tid).ok_or(EE::InvalidTarget)?;
            let old_bytes = tree.token_bytes(tid).to_vec();
            let (k, f, b) = format_scalar_spec(
                *self,
                &value,
                Some(&old),
                Some(&old_bytes),
                QuoteStyle::Double,
            )?;
            return BatchEditor::run(tree, |ed| {
                replace_single_token(ed, val_nid, 0, tid, k, f, b, None)
            });
        }
        let (parent, child_idx) = node_parent_and_slot(tree, val_nid)?;
        let (lead, trail) = node_outer_trivia(tree, val_nid);
        let ctx = BuildCtx::for_parent(tree, parent, *self);
        BatchEditor::run(tree, |ed| {
            let nv = ValueBuilder::new(ed, *self, ctx).build_value(&value, lead, trail)?;
            ed.replace_subtree(parent, child_idx, ChildId::node(nv)?);
            Ok(())
        })
    }

    fn insert(
        &self,
        tree: &mut CstTree,
        container: ChildId,
        pos: Position,
        spec: IS,
    ) -> Result<NodeId, EE> {
        let c_nid = container.as_node().ok_or(EE::InvalidTarget)?;
        let ckind = tree.kind_of(c_nid).ok_or(EE::InvalidTarget)?;
        let insert_idx = resolve_flow_insert_index(tree, c_nid, pos)?;
        let ctx = BuildCtx::for_container(tree, c_nid, *self);
        let was_empty = DF::first_item_index(tree, c_nid).is_none();
        let prev_item = DF::prev_item_before(tree, c_nid, insert_idx);
        let prev_had_comma = prev_item.is_some_and(|p| DF::item_comma_token(tree, p).is_some());

        let new_entry = BatchEditor::run(tree, |ed| {
            let (mut lead, mut trail) = (Vec::new(), Vec::new());
            if ctx.multiline {
                push_indent_trivia(ed, &ctx.indent, &mut lead)?;
                trail.push(ed.nl(ctx.nl)?);
            }
            let new_entry = match (ckind, spec) {
                (SK::OBJECT | SK::ARRAY, IS::Raw(raw)) => {
                    import_raw_entry(ed, *self, &ctx, ckind == SK::OBJECT, &raw)?
                }
                (SK::OBJECT, IS::Member { key, value }) => {
                    ValueBuilder::new(ed, *self, ctx.clone())
                        .build_member(&key, &value, lead, trail, None)?
                }
                (SK::ARRAY, IS::Item(value)) => {
                    let vn = ValueBuilder::new(ed, *self, ctx.clone())
                        .build_value(&value, lead, trail)?;
                    ed.alloc_synth_node(SK::ITEM, NF::FLOW, 0, &[ChildId::node(vn)?])?
                }
                _ => return Err(EE::InvalidTarget),
            };
            pad_single_line_footer_comment(ed, c_nid, was_empty, ctx.multiline)?;
            DF::insert_item(
                ed,
                c_nid,
                insert_idx,
                new_entry,
                self.dialect().allows_trailing_comma(),
            )?;
            Ok(new_entry)
        })?;
        harmonize_after_insert(
            tree,
            c_nid,
            ctx.multiline,
            prev_item,
            prev_had_comma,
            new_entry,
            ctx.nl,
            &ctx.comma_ws,
        )?;
        Ok(new_entry)
    }

    fn delete(
        &self,
        tree: &mut CstTree,
        target: ChildId,
        policy: CommentPolicy,
    ) -> Result<DeleteOutcome, EE> {
        let (container, child_idx, entry_nid) = resolve_entry_in_container(tree, target)?;
        let deleted_first_token = tree.first_token(entry_nid);
        let hoisted = compute_hoisted_comment(tree, container, child_idx, entry_nid, policy);
        BatchEditor::run(tree, |ed| {
            delete_item_harmonized(ed, container, child_idx, entry_nid, policy)
        })?;
        Ok(DeleteOutcome {
            deleted_first_token,
            hoisted,
        })
    }

    fn rename(&self, tree: &mut CstTree, target: ChildId, new_key: &str) -> Result<(), EE> {
        let (_, _, member_nid) = resolve_entry_in_container(tree, target)?;
        if !tree.is_kind(member_nid, SK::MEMBER) {
            return Err(EE::InvalidTarget);
        }
        let tid = member_key_token(tree, member_nid).ok_or(EE::InvalidTarget)?;
        let style = token_key_style(tree.token(tid).ok_or(EE::InvalidTarget)?);
        let (k, f, b) = format_key_token(*self, new_key, style);
        BatchEditor::run(tree, |ed| {
            replace_single_token(ed, member_nid, 0, tid, k, f, b, None)
        })
    }

    fn reorder(
        &self,
        tree: &mut CstTree,
        container: ChildId,
        new_order: &[usize],
    ) -> Result<(), EE> {
        let c_nid = container.as_node().ok_or(EE::InvalidTarget)?;
        if !is_json_container(tree, c_nid) {
            return Err(EE::InvalidTarget);
        }
        let (multiline, nl, comma_ws) = (
            is_multiline_interior(tree, c_nid),
            detect_newline_with_ancestors(tree, c_nid),
            Self::detect_comma_space(tree, c_nid),
        );
        let close_shared_line = multiline
            && DF::last_item_index(tree, c_nid)
                .and_then(|i| tree.child_node(c_nid, i))
                .and_then(|it| tree.last_token(it))
                .is_some_and(|lt| !has_nl(tree.trailing_trivia(lt)));
        BatchEditor::run(tree, |ed| DF::reorder_items(ed, c_nid, new_order))?;
        harmonize_container_after_reorder(tree, c_nid, multiline, close_shared_line, nl, &comma_ws)
    }

    fn set_fact(&self, tree: &mut CstTree, target: ChildId, fact: FactEdit) -> Result<(), EE> {
        let (sel, text) = match &fact {
            FactEdit::HeadComment(s) => (FS::HeadComment, s.as_str()),
            FactEdit::InlineComment(s) => (FS::InlineComment, s.as_str()),
            FactEdit::FooterComment(s) => (FS::FooterComment, s.as_str()),
            _ => return Err(EE::UnspellableValue),
        };
        if !self.dialect().allows_comments() {
            return Err(EE::UnspellableValue);
        }
        validate_comment_ctrl(text)?;
        mutate_comment_fact(tree, target, sel, Some(text))
    }
}

#[inline]
fn is_json_container(tree: &CstTree, nid: NodeId) -> bool {
    matches!(tree.kind_of(nid), Some(SK::OBJECT | SK::ARRAY))
}

fn decoded_member_key<'a>(
    tree: &'a CstTree,
    child: ChildId,
    dialect: JsonDialect,
) -> Option<Cow<'a, [u8]>> {
    let nid = child.as_node().filter(|&n| tree.is_kind(n, SK::MEMBER))?;
    let raw = tree.token_bytes(member_key_token(tree, nid)?);
    if let Some(inner) = raw.strip_prefix(b"\"").and_then(|s| s.strip_suffix(b"\"")) {
        if !inner.contains(&b'\\') {
            return Some(Cow::Borrowed(inner));
        }
    } else if dialect == JsonDialect::Json5 {
        let inner = raw
            .strip_prefix(b"'")
            .and_then(|s| s.strip_suffix(b"'"))
            .unwrap_or(raw);
        if !inner.contains(&b'\\') {
            return Some(Cow::Borrowed(inner));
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
    tree.child_node(obj, idx)
}

fn resolve_flow_insert_index(
    tree: &CstTree,
    container: NodeId,
    pos: Position,
) -> Result<usize, EE> {
    let kids = tree.children_of(container);
    if !is_json_container(tree, container) || kids.len() < 2 {
        return Err(EE::InvalidTarget);
    }
    let items = if matches!(pos, Position::At(_)) {
        DF::item_indices(tree, container)
    } else {
        Vec::new()
    };
    resolve_position_in_slots(tree, &items, 1, kids.len() - 1, pos, |t, a| {
        let (c, idx, _) = resolve_entry_in_container(t, a)?;
        (c == container).then_some(idx).ok_or(EE::InvalidTarget)
    })
}

fn delete_item_harmonized(
    ed: &mut BatchEditor<'_>,
    container: NodeId,
    child_idx: usize,
    entry_nid: NodeId,
    policy: CommentPolicy,
) -> Result<(), EE> {
    let t = ed.tree();
    let clear_prev = !is_multiline_interior(t, container)
        && DF::last_item_index(t, container) == Some(child_idx)
        && DF::item_comma_token(t, entry_nid).is_some();
    let prev = clear_prev
        .then(|| DF::prev_item_before(t, container, child_idx))
        .flatten();
    DF::delete_item(ed, container, child_idx, policy)?;
    if let Some(it) = prev {
        set_comma_ws(ed, it, false, &[])?;
    }
    Ok(())
}

fn mutate_comment_fact(
    tree: &mut CstTree,
    cid: ChildId,
    sel: FS,
    body: Option<&str>,
) -> Result<(), EE> {
    match sel {
        FS::HeadComment | FS::InlineComment => {
            let nid = resolve_entry_in_container(tree, cid)
                .map(|(_, _, e)| e)
                .or_else(|_| cid.as_node().ok_or(EE::InvalidTarget))?;
            if sel == FS::HeadComment {
                let (o, tok) = tree.first_token_with_owner(nid).ok_or(EE::InvalidTarget)?;
                let (nl, ind) = (
                    detect_newline_with_ancestors(tree, o),
                    leading_indent_bytes(tree, nid),
                );
                CommentEditor::mutate_head(
                    tree,
                    o,
                    tok,
                    CommentStyle::C_STYLE,
                    &ind,
                    nl,
                    false,
                    body,
                )
            } else {
                let (o, tok) = tree.last_token_with_owner(nid).ok_or(EE::InvalidTarget)?;
                CommentEditor::mutate_inline(tree, o, tok, CommentStyle::C_STYLE, body)
            }
        }
        FS::FooterComment => {
            let c_nid = cid
                .as_node()
                .filter(|&n| tree.kind_of(n).is_some_and(SK::is_collection))
                .ok_or(EE::InvalidTarget)?;
            let ct = tree.last_child_token(c_nid).ok_or(EE::InvalidTarget)?;
            let (ml, nl, c_ind, o_ind) = (
                is_multiline_interior(tree, c_nid),
                detect_newline_with_ancestors(tree, c_nid),
                JsonCstAdapter::detect_child_indent(tree, c_nid),
                container_base_indent(tree, c_nid),
            );
            CommentEditor::mutate_footer(
                tree,
                c_nid,
                ct,
                CommentStyle::C_STYLE,
                ml,
                nl,
                &c_ind,
                &o_ind,
                body,
            )
        }
        _ => Err(EE::UnspellableValue),
    }
}

fn pad_single_line_footer_comment(
    ed: &mut BatchEditor<'_>,
    c_nid: NodeId,
    was_empty: bool,
    multiline: bool,
) -> Result<(), EE> {
    if was_empty
        && !multiline
        && let Some(ct) = ed.tree().last_child_token(c_nid)
    {
        let cl = ed.tree().leading_trivia(ct).to_vec();
        if cl.first().is_some_and(|p| p.kind().is_comment()) {
            let mut spaced = vec![ed.sp()?];
            spaced.extend(cl);
            ed.set_lead(c_nid, ct, spaced);
        }
    }
    Ok(())
}

fn set_comma_ws(
    ed: &mut BatchEditor<'_>,
    item: NodeId,
    keep_ws: bool,
    comma_ws: &[u8],
) -> Result<bool, EE> {
    let Some(comma) = DF::item_comma_token(ed.tree(), item) else {
        return Ok(false);
    };
    if classify_inline_trailing(ed.tree().trailing_trivia(comma)).has_inline_comment() {
        return Ok(false);
    }
    let mut tr = Vec::new();
    if keep_ws {
        push_indent_trivia(ed, comma_ws, &mut tr)?;
    }
    ed.set_trail(item, comma, tr);
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
fn harmonize_after_insert(
    tree: &mut CstTree,
    c_nid: NodeId,
    multiline: bool,
    prev_item: Option<NodeId>,
    prev_had_comma: bool,
    new_entry: NodeId,
    nl: &[u8],
    comma_ws: &[u8],
) -> Result<(), EE> {
    let last_item = (!multiline)
        .then(|| DF::last_item_index(tree, c_nid).and_then(|i| tree.child_node(c_nid, i)))
        .flatten();
    let (mut ed, mut dirty) = (BatchEditor::new(tree), false);
    if multiline {
        if let Some(pn) = prev_item
            && let Some((lo, lt)) = ed.tree().last_token_with_owner(pn)
        {
            dirty |= ensure_trailing_nl(&mut ed, lo, lt, nl, true)?;
        }
    } else {
        if let Some(p) = prev_item.filter(|_| !prev_had_comma) {
            dirty |= set_comma_ws(&mut ed, p, true, comma_ws)?;
        }
        dirty |= set_comma_ws(&mut ed, new_entry, last_item != Some(new_entry), comma_ws)?;
    }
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
) -> Result<(), EE> {
    let items: Vec<NodeId> = DF::item_indices(tree, c_nid)
        .into_iter()
        .filter_map(|i| tree.child_node(c_nid, i))
        .collect();
    let (mut ed, mut dirty) = (BatchEditor::new(tree), false);
    for (pos, &item) in items.iter().enumerate() {
        let is_last = pos + 1 == items.len();
        if !multiline {
            dirty |= set_comma_ws(&mut ed, item, !is_last, comma_ws)?;
        } else if !is_last && let Some((lo, lt)) = ed.tree().last_token_with_owner(item) {
            dirty |= ensure_trailing_nl(&mut ed, lo, lt, nl, true)?;
        }
    }
    if close_shared_line
        && let Some(&last_item) = items.last()
        && let Some(lt) = ed.tree().last_token(last_item)
        && has_nl(ed.tree().trailing_trivia(lt))
        && let Some(ct) = ed.tree().last_child_token(c_nid)
    {
        let t = ed.tree();
        let cl = t.leading_trivia(ct);
        if !cl.is_empty() && cl.iter().all(|p| p.kind().is_horizontal_ws()) {
            let cur: Vec<u8> = cl
                .iter()
                .flat_map(|&p| t.trivia_bytes(p).iter().copied())
                .collect();
            let own = leading_indent_bytes(t, c_nid);
            let p = t.parent_of(c_nid);
            let base = if !own.is_empty() {
                own
            } else if t.kind_of(p).is_some_and(SK::is_entry_or_item) {
                leading_indent_bytes(t, p)
            } else {
                Vec::new()
            };
            if cur != base {
                let mut want = Vec::new();
                push_indent_trivia(&mut ed, &base, &mut want)?;
                ed.set_lead(c_nid, ct, want);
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
) -> Result<DeleteOutcome, EE> {
    let (src_c, src_idx, entry_nid) = resolve_entry_in_container(tree, src_cid)?;
    let dst_nid = dst_container.as_node().ok_or(EE::InvalidTarget)?;
    if tree.kind_of(src_c) != tree.kind_of(dst_nid) || tree.is_ancestor_of(entry_nid, dst_nid) {
        return Err(EE::InvalidTarget);
    }
    let insert_idx = resolve_flow_insert_index(tree, dst_nid, pos)?;
    if src_c == dst_nid && (insert_idx == src_idx || insert_idx == src_idx + 1) {
        return Ok(DeleteOutcome::default());
    }

    let (dst_ml, dst_nl, dst_ind, dst_comma_ws, allow_tr) = (
        is_multiline_interior(tree, dst_nid),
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
    let skip_comma = DF::item_comma_token(tree, entry_nid);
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
            .any(|(k, b)| is_unblockable_lc(*k, b))
    {
        return Err(EE::LayoutConflict);
    }

    let dst_was_empty = DF::first_item_index(tree, dst_nid).is_none();
    let dst_prev = DF::prev_item_before(tree, dst_nid, insert_idx);
    let dst_prev_had_comma = dst_prev.is_some_and(|p| DF::item_comma_token(tree, p).is_some());
    let keep_trailing = allow_tr && DF::detect_trailing_comma(tree, dst_nid);

    let cloned = BatchEditor::run(tree, |ed| {
        let (lead, trail) =
            build_entry_outer_trivia(ed, &attached_lead, &inline_trail, dst_ml, &dst_ind, dst_nl)?;
        let cloned = clone_subtree(ed, None, entry_nid, skip_comma, &lead, &trail)?;
        if src_c == dst_nid {
            apply_hoisted_comment(ed, hoisted.as_ref());
            DF::move_item_in_place(
                ed,
                src_c,
                src_idx,
                insert_idx,
                cloned,
                dst_ml,
                keep_trailing,
            )?;
        } else {
            delete_item_harmonized(ed, src_c, src_idx, entry_nid, policy)?;
            pad_single_line_footer_comment(ed, dst_nid, dst_was_empty, dst_ml)?;
            DF::insert_item(ed, dst_nid, insert_idx, cloned, allow_tr)?;
        }
        Ok(cloned)
    })?;

    if src_c == dst_nid {
        harmonize_container_after_reorder(tree, src_c, dst_ml, false, dst_nl, &dst_comma_ws)?;
    } else {
        harmonize_after_insert(
            tree,
            dst_nid,
            dst_ml,
            dst_prev,
            dst_prev_had_comma,
            cloned,
            dst_nl,
            &dst_comma_ws,
        )?;
    }
    Ok(DeleteOutcome {
        deleted_first_token,
        hoisted,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_bytes_rejects_invalid_jsonc_and_json5() {
        let jsonc = JsonCstAdapter::new(JsonDialect::Jsonc);
        assert!(jsonc.validate_bytes(b"/* ok */ {\"a\": 1,}").is_ok());
        assert!(jsonc.validate_bytes(b"{ 'a': 1 }").is_err());
        assert!(jsonc.validate_bytes(b"{\"a\": ").is_err());

        let json5 = JsonCstAdapter::new(JsonDialect::Json5);
        assert!(json5.validate_bytes(b"{ a: 'hi', b: 0x10, }").is_ok());
        assert!(json5.validate_bytes(b"{ a: }").is_err());
    }
}
